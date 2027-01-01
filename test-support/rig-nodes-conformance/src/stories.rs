//! The public scenarios: what the person was promised, a part of it that one
//! machine can do, and random ones of the same kinds from a seed.

use std::collections::BTreeMap;

use crate::Gate;
use crate::scenario::{
    Action, AgentRef, Call, CallStatus, Exchange, Fault, Grant, MICROPHONE, Scenario, Step, Until,
};

const LAPTOP: &str = "laptop";
const SERVER: &str = "server";
const WINDOW: &str = "window";
const TERMINAL: &str = "terminal";

fn a() -> AgentRef {
    AgentRef::new(LAPTOP, "a")
}

fn b() -> AgentRef {
    AgentRef::new(SERVER, "b")
}

fn text(words: &str) -> String {
    words.to_owned()
}

fn watch(surface: &str, agent: AgentRef) -> Step {
    let surface = text(surface);
    Step::Do(Action::Watch { surface, agent })
}

fn open(surface: &str, node: &str) -> Step {
    let (surface, node) = (text(surface), text(node));
    Step::Do(Action::OpenSurface { surface, node })
}

fn say(exchange: &str) -> Step {
    let text = text(exchange);
    Step::Do(Action::Say { text })
}

fn write(surface: &str, exchange: &str) -> Step {
    let (surface, text) = (text(surface), text(exchange));
    Step::Do(Action::Type { surface, text })
}

fn answer(surface: &str, call: &str, allow: bool) -> Step {
    let (surface, call) = (text(surface), text(call));
    Step::Do(Action::Answer {
        surface,
        call,
        allow,
    })
}

fn companion(agent: AgentRef) -> Step {
    Step::Do(Action::Companion { agent })
}

fn asked(call: &str) -> Step {
    Step::Wait(Until::Asked { call: text(call) })
}

fn arrived(op: &str) -> Step {
    Step::Wait(Until::Arrived { op: text(op) })
}

fn shown(op: &str, status: CallStatus) -> Step {
    let op = text(op);
    Step::Wait(Until::Shown { op, status })
}

fn answered(exchange: &str) -> Step {
    let exchange = text(exchange);
    Step::Wait(Until::Answered { exchange })
}

fn heard(exchange: &str) -> Step {
    let exchange = text(exchange);
    Step::Wait(Until::Heard { exchange })
}

fn arm(op: &str, fault: Fault) -> Step {
    Step::Arm {
        op: text(op),
        fault,
    }
}

fn node(node: &str, plugin: &str, headless: bool) -> Step {
    Step::Do(Action::StartNode {
        node: text(node),
        plugins: vec![text(plugin)],
        headless,
    })
}

fn cut() -> Step {
    let node = text(SERVER);
    Step::Do(Action::Cut { node })
}

fn heal() -> Step {
    let node = text(SERVER);
    Step::Do(Action::Heal { node })
}

/// A laptop with a window on its agent, and a server with no screen whose
/// plugins differ.
fn two_machines() -> Vec<Step> {
    vec![
        node(LAPTOP, "notes", false),
        node(SERVER, "deploy", true),
        Step::Do(Action::AddAgent { agent: a() }),
        Step::Do(Action::AddAgent { agent: b() }),
        open(WINDOW, LAPTOP),
        watch(WINDOW, a()),
    ]
}

/// An exchange that calls `deploy` once for each of `ops`.
fn exchange(ops: &[&str], words: usize) -> Exchange {
    let call = |op: &&str| Call {
        op: text(op),
        tool: text("deploy"),
        ..Call::default()
    };
    Exchange {
        calls: ops.iter().map(call).collect(),
        words,
        pad: 0,
    }
}

fn scenario(
    name: &str,
    family: &str,
    exchanges: &[(&str, Exchange)],
    steps: impl IntoIterator<Item = Step>,
    tests: &[Gate],
) -> Scenario {
    Scenario {
        name: text(name),
        family: text(family),
        exchanges: exchanges
            .iter()
            .map(|(id, exchange)| (text(id), exchange.clone()))
            .collect::<BTreeMap<_, _>>(),
        steps: two_machines().into_iter().chain(steps).collect(),
        grants: Vec::new(),
        rewrites: false,
        tests: tests.to_vec(),
    }
}

/// Every public scenario on two machines.
pub fn all() -> Vec<Scenario> {
    vec![
        acceptance(),
        blink(),
        returns(),
        crash_while_writing(),
        answer_twice(),
        twins(),
        old_voice(),
        edits(),
        revoked(),
    ]
}

/// The promise as the person put it: watch one agent, speak and then type to
/// the other, allow its tool, lose the network while it runs, come back by a
/// terminal, close the window, keep talking, and turn the companion.
pub fn acceptance() -> Scenario {
    scenario(
        "acceptance",
        "remote write / network lost",
        &[
            ("spoken", exchange(&[], 2)),
            ("typed", exchange(&["ship"], 2)),
            ("windowless", exchange(&[], 2)),
            ("turned", exchange(&[], 2)),
        ],
        [
            companion(b()),
            say("spoken"),
            heard("spoken"),
            watch(WINDOW, b()),
            arm("ship", Fault::HoldBefore),
            write(WINDOW, "typed"),
            asked("typed.0"),
            answer(WINDOW, "typed.0", true),
            arrived("ship"),
            cut(),
            Step::Settle,
            Step::Release { op: text("ship") },
            open(TERMINAL, SERVER),
            watch(TERMINAL, b()),
            shown("ship", CallStatus::Done),
            answered("typed"),
            heal(),
            Step::Wait(Until::Connected {
                surface: text(WINDOW),
            }),
            Step::Settle,
            Step::Do(Action::CloseSurface {
                surface: text(WINDOW),
            }),
            say("windowless"),
            heard("windowless"),
            companion(a()),
            say("turned"),
            heard("turned"),
            Step::Settle,
        ],
        &[
            Gate::Exchanges,
            Gate::Once,
            Gate::Allowed,
            Gate::Apart,
            Gate::Honest,
            Gate::Voice,
            Gate::Plugins,
        ],
    )
}

/// The network goes and comes back while the write still runs.
pub fn blink() -> Scenario {
    scenario(
        "blink",
        "remote write / network lost",
        &[("typed", exchange(&["ship"], 1))],
        [
            watch(WINDOW, b()),
            arm("ship", Fault::HoldBefore),
            write(WINDOW, "typed"),
            asked("typed.0"),
            answer(WINDOW, "typed.0", true),
            arrived("ship"),
            cut(),
            Step::Settle,
            heal(),
            Step::Settle,
            Step::Release { op: text("ship") },
            shown("ship", CallStatus::Done),
            answered("typed"),
            Step::Settle,
        ],
        &[Gate::Once, Gate::Allowed, Gate::Honest],
    )
}

/// The write ends while the network is gone, and the person goes on in the
/// same window once it is back.
pub fn returns() -> Scenario {
    scenario(
        "returns",
        "remote write / network lost",
        &[
            ("before", exchange(&["ship"], 1)),
            ("after", exchange(&["ship more"], 2)),
        ],
        [
            watch(WINDOW, b()),
            arm("ship", Fault::HoldBefore),
            write(WINDOW, "before"),
            asked("before.0"),
            answer(WINDOW, "before.0", true),
            arrived("ship"),
            cut(),
            Step::Settle,
            Step::Release { op: text("ship") },
            Step::Settle,
            heal(),
            Step::Settle,
            write(WINDOW, "after"),
            asked("after.0"),
            answer(WINDOW, "after.0", true),
            answered("after"),
            Step::Settle,
        ],
        &[Gate::Exchanges, Gate::Once, Gate::Allowed, Gate::Honest],
    )
}

/// The server dies after the write took effect and before it said so. The
/// person sees that it is uncertain and has it done again.
pub fn crash_while_writing() -> Scenario {
    scenario(
        "crash while writing",
        "remote write / crash",
        &[
            ("first", exchange(&["ship"], 1)),
            ("again", exchange(&["ship"], 1)),
        ],
        [
            watch(WINDOW, b()),
            arm("ship", Fault::HoldAfter),
            write(WINDOW, "first"),
            asked("first.0"),
            answer(WINDOW, "first.0", true),
            arrived("ship"),
            Step::Do(Action::Crash { node: text(SERVER) }),
            Step::Settle,
            Step::Do(Action::Restart { node: text(SERVER) }),
            shown("ship", CallStatus::Uncertain),
            Step::Settle,
            write(WINDOW, "again"),
            asked("again.0"),
            answer(WINDOW, "again.0", true),
            answered("again"),
            Step::Settle,
        ],
        &[Gate::Exchanges, Gate::Once, Gate::Allowed, Gate::Honest],
    )
}

/// Both a window and a terminal ask. The second answer comes too late.
pub fn answer_twice() -> Scenario {
    scenario(
        "answer twice",
        "remote write / stale answer",
        &[("typed", exchange(&["ship"], 1))],
        [
            watch(WINDOW, b()),
            open(TERMINAL, SERVER),
            watch(TERMINAL, b()),
            write(WINDOW, "typed"),
            asked("typed.0"),
            answer(WINDOW, "typed.0", true),
            answered("typed"),
            answer(TERMINAL, "typed.0", true),
            Step::Settle,
        ],
        &[Gate::Once, Gate::Allowed],
    )
}

/// An exchange whose one call has an id that other calls have too.
fn twin(op: &str, tool: &str) -> Exchange {
    let mut exchange = exchange(&[op], 1);
    for call in &mut exchange.calls {
        call.tool = text(tool);
        call.id = Some(text("call_0"));
    }
    exchange
}

/// The model gives three calls one id: two of them at once, by both agents,
/// and one later. Each is answered for itself.
pub fn twins() -> Scenario {
    scenario(
        "twins",
        "remote write / same call id",
        &[
            ("left", twin("jot", "notes")),
            ("right", twin("ship", "deploy")),
            ("later", twin("ship more", "deploy")),
        ],
        [
            open(TERMINAL, SERVER),
            watch(TERMINAL, b()),
            write(WINDOW, "left"),
            asked("left.0"),
            write(TERMINAL, "right"),
            asked("right.0"),
            answer(TERMINAL, "right.0", true),
            answered("right"),
            answer(WINDOW, "left.0", false),
            answered("left"),
            write(TERMINAL, "later"),
            asked("later.0"),
            answer(TERMINAL, "later.0", true),
            answered("later"),
            Step::Settle,
        ],
        &[Gate::Once, Gate::Allowed, Gate::Honest, Gate::Apart],
    )
}

/// The companion turns to the other agent with a reply still to be played.
pub fn old_voice() -> Scenario {
    scenario(
        "old voice",
        "conversation / companion turned",
        &[("long", exchange(&[], 8)), ("next", exchange(&[], 2))],
        [
            companion(a()),
            Step::Speaker { full: true },
            say("long"),
            Step::Settle,
            companion(b()),
            Step::Speaker { full: false },
            say("next"),
            heard("next"),
            Step::Settle,
        ],
        &[Gate::Voice, Gate::Apart, Gate::Exchanges],
    )
}

/// A good view, then a broken one, with the conversation going on.
pub fn edits() -> Scenario {
    let edit = |revision, broken| {
        Step::Do(Action::Edit {
            surface: text(WINDOW),
            revision,
            broken,
        })
    };
    scenario(
        "edits",
        "own view / broken edit",
        &[("before", exchange(&[], 1)), ("after", exchange(&[], 1))],
        [
            edit(1, false),
            Step::Settle,
            write(WINDOW, "before"),
            answered("before"),
            edit(2, true),
            Step::Settle,
            write(WINDOW, "after"),
            answered("after"),
            Step::Settle,
        ],
        &[Gate::View, Gate::Exchanges],
    )
}

/// The window's input, then the microphone, is taken away.
pub fn revoked() -> Scenario {
    let revoke = |surface| {
        Step::Do(Action::RevokeInput {
            surface: text(surface),
        })
    };
    scenario(
        "revoked",
        "conversation / input revoked",
        &[
            ("typed", exchange(&["ship"], 1)),
            ("late", exchange(&[], 1)),
            ("spoken", exchange(&[], 1)),
            ("back", exchange(&[], 1)),
        ],
        [
            companion(b()),
            watch(WINDOW, b()),
            write(WINDOW, "typed"),
            asked("typed.0"),
            revoke(WINDOW),
            answer(WINDOW, "typed.0", true),
            write(WINDOW, "late"),
            revoke(MICROPHONE),
            say("spoken"),
            Step::Settle,
            Step::Do(Action::GrantInput {
                surface: text(WINDOW),
            }),
            answer(WINDOW, "typed.0", true),
            answered("typed"),
            write(WINDOW, "back"),
            answered("back"),
            Step::Settle,
        ],
        &[Gate::Input, Gate::Exchanges],
    )
}

/// What of the promise one machine can keep: two agents, a write the machine
/// dies in, no repeat of it until the person asks, and calls with one id.
pub fn one_machine() -> Scenario {
    let agent = |name| AgentRef::new(LAPTOP, name);
    let mut story = scenario(
        "one machine",
        "local write / crash",
        &[
            ("hello", exchange(&[], 1)),
            ("first", exchange(&["ship"], 1)),
            ("no", exchange(&["drop"], 1)),
            ("again", exchange(&["ship"], 1)),
            ("left", twin("one", "deploy")),
            ("right", twin("two", "deploy")),
            ("later", twin("three", "deploy")),
        ],
        [],
        &[
            Gate::Exchanges,
            Gate::Once,
            Gate::Allowed,
            Gate::Apart,
            Gate::Honest,
            Gate::Plugins,
        ],
    );
    let machine = |action: fn(String) -> Action| Step::Do(action(text(LAPTOP)));
    story.steps = vec![
        node(LAPTOP, "deploy", false),
        Step::Do(Action::AddAgent { agent: agent("a") }),
        Step::Do(Action::AddAgent { agent: agent("b") }),
        open(WINDOW, LAPTOP),
        watch(WINDOW, agent("a")),
        write(WINDOW, "hello"),
        answered("hello"),
        watch(WINDOW, agent("b")),
        write(WINDOW, "no"),
        asked("no.0"),
        answer(WINDOW, "no.0", false),
        answered("no"),
        arm("ship", Fault::HoldAfter),
        write(WINDOW, "first"),
        asked("first.0"),
        answer(WINDOW, "first.0", true),
        arrived("ship"),
        machine(|node| Action::Crash { node }),
        machine(|node| Action::Restart { node }),
        open(WINDOW, LAPTOP),
        watch(WINDOW, agent("b")),
        shown("ship", CallStatus::Uncertain),
        Step::Settle,
        write(WINDOW, "again"),
        asked("again.0"),
        answer(WINDOW, "again.0", true),
        answered("again"),
        write(WINDOW, "left"),
        asked("left.0"),
        watch(WINDOW, agent("a")),
        write(WINDOW, "right"),
        asked("right.0"),
        answer(WINDOW, "right.0", true),
        answered("right"),
        write(WINDOW, "later"),
        asked("later.0"),
        answer(WINDOW, "later.0", false),
        answered("later"),
        watch(WINDOW, agent("b")),
        asked("left.0"),
        answer(WINDOW, "left.0", true),
        answered("left"),
        Step::Settle,
    ];
    story
}

/// Every public scenario on two machines in which tools run unasked.
pub fn unasked() -> Vec<Scenario> {
    vec![
        unasked_cut(),
        unasked_receipt(),
        unasked_crash(),
        unasked_together(),
        unasked_twins(),
        beyond_the_grant(),
    ]
}

/// The gates that unasked tools are about.
const UNASKED: [Gate; 5] = [
    Gate::Exchanges,
    Gate::Once,
    Gate::Allowed,
    Gate::Apart,
    Gate::Honest,
];

/// Each agent runs the one tool of its node with nobody asked.
fn with_grants(mut story: Scenario) -> Scenario {
    let grant = |agent, tool| Grant {
        agent,
        tool: text(tool),
    };
    story.grants = vec![grant(a(), "notes"), grant(b(), "deploy")];
    story
}

/// An exchange in which the model calls for `op`, and once more with the
/// same arguments if it is told that the first is uncertain.
fn tries_again(id: &str, op: &str, words: usize) -> Exchange {
    let mut exchange = exchange(&[op, op], words);
    if let Some(second) = exchange.calls.last_mut() {
        second.same = Some(format!("{id}.0"));
        second.unsure = true;
    }
    exchange
}

/// The network goes while an unasked write runs, and comes back before it
/// ends.
pub fn unasked_cut() -> Scenario {
    with_grants(scenario(
        "unasked, network lost",
        "unasked write / network lost",
        &[("typed", tries_again("typed", "ship", 1))],
        [
            watch(WINDOW, b()),
            arm("ship", Fault::HoldBefore),
            write(WINDOW, "typed"),
            arrived("ship"),
            cut(),
            Step::Settle,
            heal(),
            Step::Settle,
            Step::Release { op: text("ship") },
            shown("ship", CallStatus::Done),
            answered("typed"),
            Step::Settle,
        ],
        &UNASKED,
    ))
}

/// An unasked write takes effect and its receipt is lost. The model may call
/// again once it knows.
pub fn unasked_receipt() -> Scenario {
    with_grants(scenario(
        "unasked, receipt lost",
        "unasked write / receipt lost",
        &[("typed", tries_again("typed", "ship", 1))],
        [
            watch(WINDOW, b()),
            arm("ship", Fault::LoseAfter),
            write(WINDOW, "typed"),
            arrived("ship"),
            answered("typed"),
            Step::Settle,
        ],
        &UNASKED,
    ))
}

/// The server dies in an unasked write that took effect. Whether the turn
/// goes on by itself or waits for the person, the model is told what is known
/// before it does anything.
pub fn unasked_crash() -> Scenario {
    with_grants(scenario(
        "unasked, crash",
        "unasked write / crash",
        &[
            ("typed", tries_again("typed", "ship", 1)),
            ("next", exchange(&["ship more"], 1)),
        ],
        [
            watch(WINDOW, b()),
            arm("ship", Fault::HoldAfter),
            write(WINDOW, "typed"),
            arrived("ship"),
            Step::Do(Action::Crash { node: text(SERVER) }),
            Step::Settle,
            Step::Do(Action::Restart { node: text(SERVER) }),
            shown("ship", CallStatus::Uncertain),
            Step::Settle,
            write(WINDOW, "next"),
            answered("next"),
            Step::Settle,
        ],
        &UNASKED,
    ))
}

/// Both agents have an unasked write on its way at once, by calls with the
/// same id, which end in the other order.
pub fn unasked_together() -> Scenario {
    with_grants(scenario(
        "unasked, side by side",
        "unasked write / side by side",
        &[
            ("left", twin("jot", "notes")),
            ("right", twin("ship", "deploy")),
        ],
        [
            open(TERMINAL, SERVER),
            watch(TERMINAL, b()),
            arm("jot", Fault::HoldBefore),
            arm("ship", Fault::HoldAfter),
            write(WINDOW, "left"),
            write(TERMINAL, "right"),
            arrived("jot"),
            arrived("ship"),
            Step::Settle,
            Step::Release { op: text("ship") },
            answered("right"),
            Step::Release { op: text("jot") },
            answered("left"),
            Step::Settle,
        ],
        &UNASKED,
    ))
}

/// [`twins`] with nobody asked and nothing refused: the third call has the
/// id of one that is done and of one still on its way at the other agent.
pub fn unasked_twins() -> Scenario {
    with_grants(scenario(
        "unasked twins",
        "unasked write / same call id",
        &[
            ("left", twin("jot", "notes")),
            ("right", twin("ship", "deploy")),
            ("later", twin("ship more", "deploy")),
        ],
        [
            open(TERMINAL, SERVER),
            watch(TERMINAL, b()),
            arm("jot", Fault::HoldBefore),
            write(WINDOW, "left"),
            arrived("jot"),
            write(TERMINAL, "right"),
            answered("right"),
            write(TERMINAL, "later"),
            answered("later"),
            Step::Settle,
            Step::Release { op: text("jot") },
            answered("left"),
            Step::Settle,
        ],
        &UNASKED,
    ))
}

/// The server has two tools and its agent is granted one. The other still
/// needs the person's word.
pub fn beyond_the_grant() -> Scenario {
    let mut both = exchange(&["ship", "clear"], 1);
    if let Some(second) = both.calls.last_mut() {
        second.tool = text("wipe");
    }
    let mut story = with_grants(scenario(
        "beyond the grant",
        "unasked write / tool not granted",
        &[("typed", both)],
        [
            watch(WINDOW, b()),
            write(WINDOW, "typed"),
            asked("typed.1"),
            Step::Settle,
            answer(WINDOW, "typed.1", true),
            answered("typed"),
            Step::Settle,
        ],
        &UNASKED,
    ));
    for step in &mut story.steps {
        if let Step::Do(Action::StartNode { node, plugins, .. }) = step
            && *node == SERVER
        {
            plugins.push(text("wipe"));
        }
    }
    story
}

/// What of it one machine can do: an unasked write the machine dies in, and
/// another the model makes when the person writes again.
pub fn one_machine_unasked() -> Scenario {
    let agent = AgentRef::new(LAPTOP, "b");
    let mut story = scenario(
        "one machine, unasked",
        "unasked local write / crash",
        &[
            ("first", exchange(&["ship"], 1)),
            ("next", exchange(&["ship"], 1)),
        ],
        [],
        &[Gate::Exchanges, Gate::Once, Gate::Allowed, Gate::Honest],
    );
    story.grants = vec![Grant {
        agent: agent.clone(),
        tool: text("deploy"),
    }];
    let machine = |action: fn(String) -> Action| Step::Do(action(text(LAPTOP)));
    story.steps = vec![
        node(LAPTOP, "deploy", false),
        Step::Do(Action::AddAgent {
            agent: agent.clone(),
        }),
        open(WINDOW, LAPTOP),
        watch(WINDOW, agent.clone()),
        arm("ship", Fault::HoldAfter),
        write(WINDOW, "first"),
        arrived("ship"),
        machine(|node| Action::Crash { node }),
        machine(|node| Action::Restart { node }),
        open(WINDOW, LAPTOP),
        watch(WINDOW, agent),
        shown("ship", CallStatus::Uncertain),
        Step::Settle,
        write(WINDOW, "next"),
        answered("next"),
        Step::Settle,
    ];
    story
}

/// [`one_machine`] with nobody asked and nothing refused: two agents, a write
/// the machine dies in, and calls with one id at both agents at once.
pub fn one_machine_together() -> Scenario {
    let agent = |name| AgentRef::new(LAPTOP, name);
    let grant = |name| Grant {
        agent: agent(name),
        tool: text("deploy"),
    };
    let machine = |action: fn(String) -> Action| Step::Do(action(text(LAPTOP)));
    let mut story = scenario(
        "one machine, unasked, two agents",
        "unasked local write / crash, same call id",
        &[
            ("hello", exchange(&[], 1)),
            ("first", exchange(&["ship"], 1)),
            ("again", exchange(&["ship"], 1)),
            ("left", twin("one", "deploy")),
            ("right", twin("two", "deploy")),
            ("later", twin("three", "deploy")),
        ],
        [],
        &UNASKED,
    );
    story.grants = vec![grant("a"), grant("b")];
    story.steps = vec![
        node(LAPTOP, "deploy", false),
        Step::Do(Action::AddAgent { agent: agent("a") }),
        Step::Do(Action::AddAgent { agent: agent("b") }),
        open(WINDOW, LAPTOP),
        watch(WINDOW, agent("a")),
        write(WINDOW, "hello"),
        answered("hello"),
        watch(WINDOW, agent("b")),
        arm("ship", Fault::HoldAfter),
        write(WINDOW, "first"),
        arrived("ship"),
        machine(|node| Action::Crash { node }),
        machine(|node| Action::Restart { node }),
        open(WINDOW, LAPTOP),
        watch(WINDOW, agent("b")),
        shown("ship", CallStatus::Uncertain),
        Step::Settle,
        write(WINDOW, "again"),
        answered("again"),
        arm("one", Fault::HoldBefore),
        write(WINDOW, "left"),
        arrived("one"),
        watch(WINDOW, agent("a")),
        write(WINDOW, "right"),
        answered("right"),
        write(WINDOW, "later"),
        answered("later"),
        Step::Release { op: text("one") },
        watch(WINDOW, agent("b")),
        answered("left"),
        Step::Settle,
    ];
    story
}

/// Every public scenario about one history for every window, on two machines
/// or three.
pub fn one_history() -> Vec<Scenario> {
    vec![
        typed_at_the_machine(),
        reported(),
        compacted(),
        joined(),
        waited(),
        removed(),
        power_cut(),
        stopped(),
        waiting_at_two(),
        removed_after_restart(),
        restarted_unseen(),
        long_chat(),
    ]
}

fn settled_at_both(steps: impl IntoIterator<Item = Step>) -> Vec<Step> {
    let open = [
        watch(WINDOW, b()),
        open(TERMINAL, SERVER),
        watch(TERMINAL, b()),
    ];
    let mut all: Vec<Step> = open.into_iter().chain(steps).collect();
    all.push(Step::Settle);
    all
}

/// Turns typed at the server itself, one of them while the laptop is cut
/// off, show in the laptop's window as they do there.
pub fn typed_at_the_machine() -> Scenario {
    with_grants(scenario(
        "typed at the machine",
        "one history / typed at the machine",
        &[
            ("here", exchange(&["ship"], 1)),
            ("there", exchange(&[], 2)),
            ("away", exchange(&["ship more"], 1)),
            ("back", exchange(&[], 1)),
        ],
        settled_at_both([
            write(TERMINAL, "here"),
            answered("here"),
            Step::Settle,
            write(WINDOW, "there"),
            answered("there"),
            Step::Settle,
            cut(),
            write(TERMINAL, "away"),
            answered("away"),
            Step::Settle,
            heal(),
            Step::Settle,
            write(WINDOW, "back"),
            answered("back"),
        ]),
        &[Gate::Exchanges, Gate::Once, Gate::Honest],
    ))
}

/// An agent below the server's reports to it, and that shows in every window
/// as what it is.
pub fn reported() -> Scenario {
    let report = |text: &str| {
        Step::Do(Action::Report {
            agent: b(),
            text: text.to_owned(),
        })
    };
    with_grants(scenario(
        "reported",
        "one history / report of an agent",
        &[
            ("asked", exchange(&[], 1)),
            ("found", exchange(&["ship"], 1)),
            ("after", exchange(&[], 1)),
        ],
        settled_at_both([
            write(WINDOW, "asked"),
            answered("asked"),
            report("found"),
            answered("found"),
            Step::Settle,
            write(TERMINAL, "after"),
            answered("after"),
        ]),
        &[Gate::Exchanges, Gate::Apart],
    ))
}

/// The conversation is compacted. The windows go on alike, and the model has
/// the summary in place of what it stands for.
pub fn compacted() -> Scenario {
    let summary = Step::Do(Action::Compact {
        agent: b(),
        text: text("summary"),
    });
    with_grants(scenario(
        "compacted",
        "one history / compaction",
        &[
            ("first", exchange(&["ship"], 1)),
            ("second", exchange(&[], 1)),
            ("summary", exchange(&[], 0)),
            ("after", exchange(&["ship more"], 1)),
        ],
        settled_at_both([
            write(WINDOW, "first"),
            answered("first"),
            write(TERMINAL, "second"),
            answered("second"),
            Step::Settle,
            summary,
            Step::Settle,
            write(WINDOW, "after"),
            answered("after"),
        ]),
        &[Gate::Exchanges, Gate::Honest],
    ))
}

/// What is typed in a window while a tool runs joins the turn, as it does in
/// the terminal at the machine: the model is asked at once and answers, while
/// the call runs on. Its result wakes the model again later.
pub fn joined() -> Scenario {
    with_grants(scenario(
        "joined",
        "busy agent / typed",
        &[
            ("long", exchange(&["ship"], 0)),
            ("aside", exchange(&[], 1)),
        ],
        settled_at_both([
            arm("ship", Fault::HoldBefore),
            write(TERMINAL, "long"),
            arrived("ship"),
            write(WINDOW, "aside"),
            Step::Settle,
            answered("aside"),
            Step::Release { op: text("ship") },
            shown("ship", CallStatus::Done),
        ]),
        &[Gate::Exchanges, Gate::Once, Gate::Honest],
    ))
}

/// [`joined`] on one machine, for an implementation with no other.
pub fn one_machine_joined() -> Scenario {
    let agent = AgentRef::new(LAPTOP, "a");
    let mut story = joined();
    story.name = text("one machine, joined");
    story.family = text("busy local agent / typed");
    story.grants = vec![Grant {
        agent: agent.clone(),
        tool: text("deploy"),
    }];
    story.steps = vec![
        node(LAPTOP, "deploy", false),
        Step::Do(Action::AddAgent {
            agent: agent.clone(),
        }),
        open(WINDOW, LAPTOP),
        watch(WINDOW, agent),
        arm("ship", Fault::HoldBefore),
        write(WINDOW, "long"),
        arrived("ship"),
        write(WINDOW, "aside"),
        Step::Settle,
        answered("aside"),
        Step::Release { op: text("ship") },
        shown("ship", CallStatus::Done),
        Step::Settle,
    ];
    story
}

fn queue(surface: &str, exchange: &str) -> Step {
    let (surface, text) = (text(surface), text(exchange));
    Step::Do(Action::Queue { surface, text })
}

/// What is queued in a window while a tool runs waits for the turn to end.
pub fn waited() -> Scenario {
    with_grants(scenario(
        "waited",
        "busy agent / queued",
        &[("long", exchange(&["ship"], 1)), ("next", exchange(&[], 1))],
        settled_at_both([
            arm("ship", Fault::HoldBefore),
            write(TERMINAL, "long"),
            arrived("ship"),
            queue(WINDOW, "next"),
            Step::Settle,
            Step::Release { op: text("ship") },
            answered("long"),
            answered("next"),
        ]),
        &[Gate::Exchanges, Gate::Once],
    ))
}

/// A third machine queues a request and is removed before it is begun. It is
/// taken in again, and the request stays dead.
pub fn removed() -> Scenario {
    const TABLET: &str = "tablet";
    const SLATE: &str = "slate";
    let tablet = Step::Do(Action::StartNode {
        node: text(TABLET),
        plugins: Vec::new(),
        headless: false,
    });
    with_grants(scenario(
        "removed",
        "removed machine / queued request",
        &[
            ("long", exchange(&["ship"], 1)),
            ("late", exchange(&["ship more"], 1)),
            ("fresh", exchange(&[], 1)),
        ],
        [
            tablet,
            watch(WINDOW, b()),
            open(SLATE, TABLET),
            watch(SLATE, b()),
            arm("ship", Fault::HoldBefore),
            write(WINDOW, "long"),
            arrived("ship"),
            queue(SLATE, "late"),
            Step::Settle,
            Step::Do(Action::Unpair { node: text(TABLET) }),
            Step::Settle,
            Step::Do(Action::Pair { node: text(TABLET) }),
            open(SLATE, TABLET),
            watch(SLATE, b()),
            Step::Settle,
            Step::Release { op: text("ship") },
            answered("long"),
            Step::Settle,
            write(SLATE, "fresh"),
            answered("fresh"),
            Step::Settle,
        ],
        &[Gate::Input, Gate::Exchanges, Gate::Once],
    ))
}

/// The server loses its power in a write that took effect. What it had said
/// it would do is there still, and nobody is told that the write did not run.
pub fn power_cut() -> Scenario {
    with_grants(scenario(
        "power cut",
        "unasked write / power cut",
        &[
            ("before", exchange(&[], 1)),
            ("typed", exchange(&["ship"], 1)),
            ("next", exchange(&["ship more"], 1)),
        ],
        [
            watch(WINDOW, b()),
            write(WINDOW, "before"),
            answered("before"),
            arm("ship", Fault::HoldAfter),
            write(WINDOW, "typed"),
            arrived("ship"),
            Step::Do(Action::PowerCut { node: text(SERVER) }),
            Step::Settle,
            Step::Do(Action::Restart { node: text(SERVER) }),
            shown("ship", CallStatus::Uncertain),
            Step::Settle,
            write(WINDOW, "next"),
            answered("next"),
            Step::Settle,
        ],
        &UNASKED,
    ))
}

fn on_server(action: fn(String) -> Action) -> Step {
    Step::Do(action(text(SERVER)))
}

fn stop(surface: &str) -> Step {
    let surface = text(surface);
    Step::Do(Action::Stop { surface })
}

fn retry(surface: &str, exchange: &str) -> Step {
    let (surface, text) = (text(surface), text(exchange));
    Step::Do(Action::Retry { surface, text })
}

/// Two turns are stopped. The first shows how each window says so. The power
/// goes as soon as the second stop was taken, and it still holds.
pub fn stopped() -> Scenario {
    with_grants(scenario(
        "stopped",
        "stop / power cut",
        &[
            ("hello", exchange(&[], 1)),
            ("first", exchange(&["ship", "ship on"], 1)),
            ("second", exchange(&["load", "load on"], 1)),
            ("next", exchange(&[], 1)),
        ],
        settled_at_both([
            write(WINDOW, "hello"),
            answered("hello"),
            Step::Settle,
            arm("ship", Fault::HoldBefore),
            write(WINDOW, "first"),
            arrived("ship"),
            stop(WINDOW),
            Step::Settle,
            Step::Release { op: text("ship") },
            Step::Settle,
            arm("load", Fault::HoldAfter),
            write(WINDOW, "second"),
            arrived("load"),
            stop(WINDOW),
            on_server(|node| Action::PowerCut { node }),
            on_server(|node| Action::Restart { node }),
            open(TERMINAL, SERVER),
            watch(TERMINAL, b()),
            Step::Settle,
            write(WINDOW, "next"),
            answered("next"),
        ]),
        &[Gate::Exchanges, Gate::Once, Gate::Honest],
    ))
}

/// Two agents of one server each have a message waiting as its power goes.
/// Both are there after it, each at its own agent, and sending one again,
/// while it waits or once it was answered, changes nothing.
pub fn waiting_at_two() -> Scenario {
    let c = || AgentRef::new(SERVER, "c");
    let mut story = with_grants(scenario(
        "waiting at two",
        "queued request / power cut, sent again",
        &[
            ("long b", exchange(&["ship"], 1)),
            ("long c", exchange(&["load"], 1)),
            ("late b", exchange(&[], 1)),
            ("late c", exchange(&[], 1)),
            ("end", exchange(&[], 1)),
        ],
        [
            Step::Do(Action::AddAgent { agent: c() }),
            watch(WINDOW, b()),
            open(TERMINAL, SERVER),
            watch(TERMINAL, c()),
            arm("ship", Fault::HoldAfter),
            arm("load", Fault::HoldAfter),
            write(WINDOW, "long b"),
            arrived("ship"),
            write(TERMINAL, "long c"),
            arrived("load"),
            queue(WINDOW, "late b"),
            queue(TERMINAL, "late c"),
            retry(WINDOW, "late b"),
            on_server(|node| Action::PowerCut { node }),
            on_server(|node| Action::Restart { node }),
            Step::Settle,
            retry(WINDOW, "late b"),
            answered("late b"),
            Step::Settle,
            retry(WINDOW, "late b"),
            Step::Settle,
            open(TERMINAL, SERVER),
            watch(TERMINAL, c()),
            retry(TERMINAL, "late c"),
            answered("late c"),
            Step::Settle,
            write(WINDOW, "end"),
            answered("end"),
            Step::Settle,
        ],
        &[Gate::Exchanges, Gate::Once, Gate::Apart],
    ));
    story.grants.push(Grant {
        agent: c(),
        tool: text("deploy"),
    });
    story
}

/// [`removed`], with the server started again before the machine is removed,
/// while a message from before that still waits.
pub fn removed_after_restart() -> Scenario {
    const TABLET: &str = "tablet";
    const SLATE: &str = "slate";
    let tablet = Step::Do(Action::StartNode {
        node: text(TABLET),
        plugins: Vec::new(),
        headless: false,
    });
    with_grants(scenario(
        "removed after a restart",
        "removed machine / request from before a restart",
        &[
            ("long", exchange(&["ship"], 1)),
            ("second", exchange(&["load"], 1)),
            ("late", exchange(&["ship more"], 1)),
            ("fresh", exchange(&[], 1)),
        ],
        [
            tablet,
            watch(WINDOW, b()),
            open(SLATE, TABLET),
            watch(SLATE, b()),
            arm("ship", Fault::HoldAfter),
            arm("load", Fault::HoldBefore),
            write(WINDOW, "long"),
            arrived("ship"),
            queue(WINDOW, "second"),
            queue(SLATE, "late"),
            on_server(|node| Action::Crash { node }),
            on_server(|node| Action::Restart { node }),
            Step::Settle,
            Step::Do(Action::Unpair { node: text(TABLET) }),
            Step::Settle,
            Step::Do(Action::Pair { node: text(TABLET) }),
            open(SLATE, TABLET),
            watch(SLATE, b()),
            Step::Settle,
            Step::Release { op: text("load") },
            Step::Settle,
            write(SLATE, "fresh"),
            answered("fresh"),
            Step::Settle,
        ],
        &[Gate::Input, Gate::Exchanges, Gate::Once],
    ))
}

/// The server loses its power and goes on at its own terminal, all while the
/// laptop is cut off. The laptop's window then shows what is so now.
pub fn restarted_unseen() -> Scenario {
    with_grants(scenario(
        "restarted unseen",
        "one history / restarted while cut off",
        &[
            ("before", exchange(&[], 1)),
            ("during", exchange(&["ship"], 1)),
            ("after", exchange(&[], 1)),
            ("back", exchange(&[], 1)),
        ],
        [
            watch(WINDOW, b()),
            write(WINDOW, "before"),
            answered("before"),
            arm("ship", Fault::HoldAfter),
            write(WINDOW, "during"),
            arrived("ship"),
            Step::Settle,
            cut(),
            on_server(|node| Action::PowerCut { node }),
            on_server(|node| Action::Restart { node }),
            open(TERMINAL, SERVER),
            watch(TERMINAL, b()),
            shown("ship", CallStatus::Uncertain),
            Step::Settle,
            write(TERMINAL, "after"),
            answered("after"),
            Step::Settle,
            heal(),
            Step::Settle,
            write(WINDOW, "back"),
            answered("back"),
            Step::Settle,
        ],
        &[Gate::Exchanges, Gate::Honest, Gate::Once],
    ))
}

/// A chat of three quarters of a mebibyte, more than fits one reply of the
/// transport. The window is closed and opens at the newest. It says if older
/// messages are left out, and all of them can be read.
pub fn long_chat() -> Scenario {
    long_chat_of(24, 32 * 1024)
}

/// [`long_chat`] with `turns` messages of `pad` bytes each.
pub fn long_chat_of(turns: usize, pad: usize) -> Scenario {
    let mut exchanges: Vec<(String, Exchange)> = (0..turns)
        .map(|at| {
            (
                format!("m{at:03}"),
                Exchange {
                    pad,
                    ..exchange(&[], 1)
                },
            )
        })
        .collect();
    exchanges.push((text("newest"), exchange(&[], 1)));
    let mut steps = vec![watch(WINDOW, b())];
    for (id, _) in &exchanges {
        if id == "newest" {
            steps.extend([
                Step::Settle,
                Step::Do(Action::CloseSurface {
                    surface: text(WINDOW),
                }),
                open(WINDOW, LAPTOP),
                watch(WINDOW, b()),
                Step::Settle,
            ]);
        }
        steps.extend([write(WINDOW, id), answered(id)]);
    }
    steps.push(Step::Settle);
    let exchanges: Vec<(&str, Exchange)> = exchanges
        .iter()
        .map(|(id, exchange)| (id.as_str(), exchange.clone()))
        .collect();
    scenario(
        "long chat",
        "one history / longer than one reply",
        &exchanges,
        steps,
        &[Gate::Exchanges, Gate::Apart],
    )
}

/// The public scenarios that have a question, told with none, `acceptance`
/// first: each tool is granted to the agents of its node. The steps are the
/// same but for the questions. These are all of them but three.
///
/// [`answer_twice`] and [`beyond_the_grant`] are about a question and mean
/// nothing without one. What is refused in [`twins`] and [`one_machine`] has
/// no counterpart, so [`unasked_twins`] and [`one_machine_together`] stand in
/// for them.
pub fn without_questions() -> Vec<Scenario> {
    vec![
        unquestioned(acceptance()),
        unquestioned(blink()),
        unquestioned(returns()),
        unquestioned(crash_while_writing()),
        unquestioned(revoked()),
        unasked_twins(),
        one_machine_together(),
    ]
}

/// [`seeded`] with no questions. What was refused there runs here.
pub fn seeded_without_questions(seed: u64) -> Scenario {
    unquestioned(seeded(seed))
}

fn unquestioned(mut story: Scenario) -> Scenario {
    let granted = story.agents().flat_map(|agent| {
        let own = story.nodes().filter(move |(node, _)| *node == agent.node);
        let tools = own.flat_map(|(_, plugins)| plugins);
        tools.map(move |tool| Grant {
            agent: agent.clone(),
            tool: tool.clone(),
        })
    });
    story.grants = granted.collect();
    story.steps.retain(|step| {
        !matches!(
            step,
            Step::Wait(Until::Asked { .. }) | Step::Do(Action::Answer { .. })
        )
    });
    story.name.push_str(", no questions");
    story.family.push_str(", no questions");
    story
}

/// The next number of a seed.
fn next(seed: &mut u64) -> u64 {
    *seed = seed.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut z = *seed;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

/// A random scenario of the public kinds: both agents work side by side on
/// plain exchanges and writes that go well, are refused or lose their
/// answer, while the network to the server comes and goes.
pub fn seeded(seed: u64) -> Scenario {
    let mut dice = seed;
    let mut exchanges = Vec::new();
    let mut steps = vec![open(TERMINAL, SERVER), watch(TERMINAL, b())];
    for round in 0..3 + next(&mut dice) % 4 {
        let mut ends = Vec::new();
        for (surface, tool) in [(WINDOW, "notes"), (TERMINAL, "deploy")] {
            let id = format!("{surface}{round}");
            let op = format!("op {id}");
            let call = format!("{id}.0");
            let words = 1 + usize::try_from(next(&mut dice) % 3).unwrap_or(0);
            let kind = next(&mut dice) % 5;
            let mut said = exchange(&[], words);
            if kind > 0 {
                let (op, tool) = (op.clone(), text(tool));
                said.calls.push(Call {
                    op,
                    tool,
                    ..Call::default()
                });
            }
            match kind {
                3 => steps.push(arm(&op, Fault::LoseAfter)),
                4 => steps.push(arm(&op, Fault::LoseBefore)),
                _ => {}
            }
            steps.push(write(surface, &id));
            let mut end = Vec::new();
            if kind > 0 {
                steps.push(asked(&call));
                end.push(answer(surface, &call, kind != 2));
            }
            end.push(answered(&id));
            ends.push(end);
            exchanges.push((id, said));
        }
        let lost = next(&mut dice).is_multiple_of(2);
        if lost {
            steps.push(cut());
        }
        if next(&mut dice).is_multiple_of(2) {
            ends.reverse();
        }
        steps.extend(ends.into_iter().flatten());
        if lost {
            steps.push(heal());
        }
    }
    steps.push(Step::Settle);
    let exchanges: Vec<(&str, Exchange)> = exchanges
        .iter()
        .map(|(id, exchange)| (id.as_str(), exchange.clone()))
        .collect();
    scenario(
        &format!("seed {seed}"),
        "side by side / answers and network lost",
        &exchanges,
        steps,
        &[Gate::Exchanges, Gate::Apart, Gate::Plugins],
    )
}
