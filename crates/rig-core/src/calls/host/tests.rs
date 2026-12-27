use std::sync::{Arc, Mutex};
use std::task::{Context, Waker};

use futures::channel::oneshot;
use serde_json::json;

use super::*;
use crate::kit::{Manual, Memory};
use crate::link::Recv;
use crate::live::{LiveLane, LiveSetup, LiveSocket};
use crate::message::ToolName;
use crate::providers::gemini::live::GeminiLive;

/// What the tests see of an application.
#[derive(Default)]
struct Seen {
    kept: BTreeMap<u64, Step>,
    ran: Vec<(String, oneshot::Sender<End>)>,
    asked: Vec<oneshot::Sender<Consent>>,
    unconfirmed: usize,
    full: bool,
}

#[derive(Clone, Default)]
struct Shop(Arc<Mutex<Seen>>);

impl Shop {
    fn with<T>(&self, look: impl FnOnce(&mut Seen) -> T) -> T {
        look(&mut self.0.lock().expect("no test panics with it"))
    }

    fn kept(&self) -> Vec<Step> {
        self.with(|seen| seen.kept.values().cloned().collect())
    }

    /// The oldest tool that runs, whose end is now `end`.
    fn ends(&self, end: End) -> String {
        let (tool, sender) = self.with(|seen| seen.ran.remove(0));
        assert!(sender.send(end).is_ok());
        tool
    }
}

impl Desk for Shop {
    fn tools(&self) -> Vec<(ToolDefinition, Kind)> {
        let tool = |name: &str, kind| {
            let name = ToolName::new(name).expect("a name");
            let schema = json!({"type": "object", "properties": {}});
            (ToolDefinition::new(name, "A tool.", schema), kind)
        };
        let pay = Kind {
            keyed: true,
            limit: Some(Duration::from_secs(20)),
            ..Kind::changes(Approval::Needed)
        };
        vec![tool("menu", Kind::reads()), tool("pay", pay)]
    }

    fn run(&mut self, permit: Permit) -> WasmBoxedFuture<'static, End> {
        let (sender, end) = oneshot::channel();
        self.with(|seen| seen.ran.push((permit.tool().to_owned(), sender)));
        Box::pin(async { end.await.unwrap_or(End::Unknown("It broke.".into())) })
    }

    fn ask(&mut self, _call: &Step) -> WasmBoxedFuture<'static, Consent> {
        let (sender, answer) = oneshot::channel();
        self.with(|seen| seen.asked.push(sender));
        Box::pin(async { answer.await.unwrap_or(Consent::Unanswered) })
    }

    fn save(&mut self, steps: Vec<Step>) -> Result<(), Box<dyn Error + Send + Sync>> {
        self.with(|seen| match seen.full {
            true => Err("the disk is full".into()),
            false => {
                let steps = steps.into_iter().map(|step| (step.id(), step));
                seen.kept.extend(steps);
                Ok(())
            }
        })
    }

    fn unconfirmed(&mut self, _call: &Step) {
        self.with(|seen| seen.unconfirmed += 1);
    }
}

/// A caller of the shop, on Rig's own Gemini machine.
struct Line {
    host: Host<GeminiLive, Shop>,
    link: Memory<LiveSocket>,
    clock: Manual,
}

fn session(machine: GeminiLive, link: &Memory<LiveSocket>) -> LinkSession<GeminiLive> {
    LinkSession::from_opened(machine, link.folded())
}

fn new(briefing: &Briefing) -> GeminiLive {
    GeminiLive::new(LiveSetup {
        model: "gemini-4-live".into(),
        instructions: briefing.instructions("You take orders."),
        tools: briefing.tools.clone(),
        ..LiveSetup::default()
    })
}

impl Line {
    fn open(shop: &Shop) -> Self {
        let (link, clock) = (Memory::default(), Manual::default());
        let mut line = Self {
            host: Host::open(shop.clone(), shop.kept(), Duration::ZERO, |briefing| {
                session(new(&briefing), &link)
            }),
            link,
            clock,
        };
        line.reads(json!({"setupComplete": {}}));
        line
    }

    /// The host goes on until it waits. Whether the connection is over, or what went wrong.
    fn goes_on(&mut self) -> Result<bool, String> {
        let mut cx = Context::from_waker(Waker::noop());
        loop {
            let mut event = std::pin::pin!(self.host.event(&self.clock));
            match event.as_mut().poll(&mut cx) {
                Poll::Pending => return Ok(false),
                Poll::Ready(Ok(Some(_))) => {}
                Poll::Ready(Ok(None)) => return Ok(true),
                Poll::Ready(Err(error)) => return Err(error.to_string()),
            }
        }
    }

    fn reads(&mut self, frame: Value) {
        let frame = Recv::Frame(LiveLane::Control, frame.to_string());
        self.link.script().inbound.push_back(frame);
        assert_eq!(self.goes_on(), Ok(false));
    }

    fn calls(&mut self, id: &str, tool: &str) {
        let call = json!({"id": id, "name": tool, "args": {}});
        self.reads(json!({"toolCall": {"functionCalls": [call]}}));
        self.reads(json!({"serverContent": {"turnComplete": true}}));
    }

    fn pass(&mut self, seconds: u64) {
        self.clock.advance(Duration::from_secs(seconds));
        assert_eq!(self.goes_on(), Ok(false));
    }

    /// All that went out on this connection.
    fn sent(&self) -> String {
        let script = self.link.script();
        let sent = script.sent.iter().map(|(_, frame)| frame.clone());
        sent.collect::<Vec<_>>().join("\n")
    }

    fn drops(&mut self) {
        self.link.script().cut = true;
        assert_ne!(self.goes_on(), Ok(false), "the connection is over");
    }

    fn reconnects(&mut self) {
        self.link = Memory::default();
        let link = self.link.clone();
        let now = self.clock.now();
        self.host.reconnect(now, |last, briefing| {
            session(last.for_reconnect(&briefing.facts), &link)
        });
        self.reads(json!({"setupComplete": {}}));
    }
}

/// A payment waits for its own yes, runs once, and its end is told, also where the connection
/// drops while it runs.
#[test]
fn a_payment_runs_once_after_its_yes_and_is_told_over_a_drop() {
    let shop = Shop::default();
    let mut line = Line::open(&shop);
    assert!(line.sent().contains(AFTER), "the model is offered the key");
    line.calls("c1", "pay");
    assert_eq!(shop.with(|seen| seen.ran.len()), 0);
    let ask = shop.with(|seen| seen.asked.remove(0));
    assert!(ask.send(Consent::Granted).is_ok());
    assert_eq!(line.goes_on(), Ok(false));
    assert_eq!(shop.with(|seen| seen.ran.len()), 1);
    line.drops();
    line.reconnects();
    assert!(line.sent().contains("is still running"), "{}", line.sent());
    assert_eq!(shop.ends(End::Done("Paid 4 euros.".into())), "pay");
    assert_eq!(line.goes_on(), Ok(false));
    assert!(line.sent().contains("Paid 4 euros."), "{}", line.sent());
    assert_eq!(shop.with(|seen| seen.ran.len()), 0, "once");
}

#[test]
fn nobody_at_the_counter_is_no_refusal() {
    let shop = Shop::default();
    let mut line = Line::open(&shop);
    line.calls("c1", "pay");
    let ask = shop.with(|seen| seen.asked.remove(0));
    assert!(ask.send(Consent::Unanswered).is_ok());
    assert_eq!(line.goes_on(), Ok(false));
    assert!(line.sent().contains("nobody answered"), "{}", line.sent());
    assert!(!line.sent().contains("declined"));
}

/// The host keeps the limits of the tools. A late end is told, and so is one that somebody
/// looked up after a crash.
#[test]
fn what_takes_too_long_or_was_cut_by_a_crash_is_unknown_until_somebody_knows() {
    let shop = Shop::default();
    let mut line = Line::open(&shop);
    let pays = |line: &mut Line| {
        line.calls("c1", "pay");
        let ask = shop.with(|seen| seen.asked.remove(0));
        assert!(ask.send(Consent::Granted).is_ok());
        assert_eq!(line.goes_on(), Ok(false));
    };
    pays(&mut line);
    line.pass(21);
    assert!(line.sent().contains("It is unknown whether"));
    shop.ends(End::Done("Paid at last.".into()));
    assert_eq!(line.goes_on(), Ok(false));
    assert!(line.sent().contains("Paid at last."), "{}", line.sent());

    let shop = Shop::default();
    let mut line = Line::open(&shop);
    line.calls("c1", "pay");
    let ask = shop.with(|seen| seen.asked.remove(0));
    assert!(ask.send(Consent::Granted).is_ok());
    assert_eq!(line.goes_on(), Ok(false));
    drop(line);
    let mut line = Line::open(&shop);
    assert_eq!(shop.with(|seen| seen.ran.len()), 1, "it does not run again");
    assert!(line.sent().contains("It is unknown whether"));
    let id = line.host.calls().steps().next().map(Step::id);
    let now = line.clock.now();
    let end = End::Done("The till has it.".into());
    assert!(line.host.checked(now, id.unwrap_or_default(), end).is_ok());
    assert_eq!(line.goes_on(), Ok(false));
    assert!(line.sent().contains("The till has it."), "{}", line.sent());
}

/// A tool that nobody has does nothing, and a start that cannot be saved is none.
#[test]
fn nothing_runs_that_is_unknown_or_unsaved() {
    let shop = Shop::default();
    let mut line = Line::open(&shop);
    line.calls("c1", "sing");
    assert!(line.sent().contains("There is no such tool."));
    shop.with(|seen| seen.full = true);
    let call = json!({"id": "c2", "name": "menu", "args": {}});
    let call = json!({"toolCall": {"functionCalls": [call]}});
    let call = Recv::Frame(LiveLane::Control, call.to_string());
    line.link.script().inbound.push_back(call);
    let error = line.goes_on().err().unwrap_or_default();
    assert!(error.contains("the disk is full"), "{error}");
    assert_eq!(shop.with(|seen| seen.ran.len()), 0);
}

/// The caller hangs up while a payment runs: its end is kept all the same.
#[test]
fn work_that_is_under_way_ends_after_the_call() {
    let shop = Shop::default();
    let mut line = Line::open(&shop);
    line.calls("c1", "menu");
    line.drops();
    shop.ends(End::Done("Tea.".into()));
    let mut cx = Context::from_waker(Waker::noop());
    let finished = std::pin::pin!(line.host.finish(&line.clock)).poll(&mut cx);
    assert!(matches!(finished, Poll::Ready(Ok(()))));
    let ended = |step: &Step| matches!(step.end(), Some(End::Done(_)));
    assert!(shop.kept().iter().all(ended));
}

/// A disk that is full for a while costs time and nothing else. As long as it is, `finish` says
/// so and does not wait for ever.
#[test]
fn a_failed_save_is_tried_again() {
    let shop = Shop::default();
    let mut line = Line::open(&shop);
    shop.with(|seen| seen.full = true);
    let call = json!({"id": "c1", "name": "menu", "args": {}});
    let call = json!({"toolCall": {"functionCalls": [call]}});
    let call = Recv::Frame(LiveLane::Control, call.to_string());
    line.link.script().inbound.push_back(call);
    for _ in 0..2 {
        assert!(
            line.goes_on()
                .is_err_and(|why| why.contains("the disk is full"))
        );
    }
    let mut cx = Context::from_waker(Waker::noop());
    let finished = std::pin::pin!(line.host.finish(&line.clock)).poll(&mut cx);
    assert!(matches!(finished, Poll::Ready(Err(HostError::Save(_)))));
    assert_eq!(
        shop.with(|seen| seen.ran.len()),
        0,
        "its start is not saved"
    );
    shop.with(|seen| seen.full = false);
    line.reconnects();
    assert_eq!(shop.with(|seen| seen.ran.len()), 1);
    shop.ends(End::Done("Tea.".into()));
    assert_eq!(line.goes_on(), Ok(false));
    assert!(line.sent().contains("Tea."), "{}", line.sent());
}

/// A payment that is over its limit still runs, and `finish` waits for it: its end is kept.
#[test]
fn finish_waits_for_what_is_over_its_limit() {
    let shop = Shop::default();
    let mut line = Line::open(&shop);
    line.calls("c1", "pay");
    let ask = shop.with(|seen| seen.asked.remove(0));
    assert!(ask.send(Consent::Granted).is_ok());
    assert_eq!(line.goes_on(), Ok(false));
    line.pass(21);
    let mut cx = Context::from_waker(Waker::noop());
    let finished = std::pin::pin!(line.host.finish(&line.clock)).poll(&mut cx);
    assert!(finished.is_pending(), "it still runs");
    shop.ends(End::Done("Paid at last.".into()));
    let finished = std::pin::pin!(line.host.finish(&line.clock)).poll(&mut cx);
    assert!(matches!(finished, Poll::Ready(Ok(()))));
    let ended = |step: &Step| matches!(step.end(), Some(End::Done(_)));
    assert!(shop.kept().iter().all(ended));
}
