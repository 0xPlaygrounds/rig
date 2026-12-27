//! A phone line for a coffee shop on Gemini Live, on Rig's ready [`Host`].
//!
//! The model reads the menu, puts items on the order and takes the payment, which somebody at
//! the counter has to agree to: type `y`, or `n` and why. `stop` calls off what is under way,
//! and `bye` hangs up. The order and the calls are kept in `coffee_line.json`, so that a payment
//! is not made twice whatever repeats it, drops the connection or ends the program.
//!
//! Requires `GEMINI_API_KEY`.
//!
//! ```sh
//! cargo run -p live_voice --features devices --bin coffee_line device device
//! ```

use std::collections::{BTreeMap, VecDeque};
use std::error::Error;
use std::sync::{Arc, Mutex, PoisonError};
use std::time::{Duration, Instant};

use anyhow::Result;
use futures::FutureExt;
use futures::future::BoxFuture;
use live_voice::audio::{Sink, Source};
use rig::calls::{Approval, Briefing, Consent, Desk, End, Host, HostError, Kind, Permit, Step};
use rig::completion::ToolDefinition;
use rig::link::socket::Sockets;
use rig::live::{LiveControl, LiveEvent, LiveMachine, LiveMedia, LiveSetup};
use rig::providers::gemini::{GeminiConfig, live::GeminiLive};
use rig::session::{Clock, LinkSession};
use rig::tungstenite::TungsteniteClient;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use tokio::io::{AsyncBufReadExt, BufReader};
use tokio::sync::oneshot;

const FILE: &str = "coffee_line.json";
const MENU: [(&str, u64); 3] = [("latte", 420), ("espresso", 280), ("tea", 300)];

/// What the program keeps.
#[derive(Default, Serialize, Deserialize)]
struct Book {
    cents: u64,
    paid: bool,
    calls: BTreeMap<u64, Step>,
}

#[derive(Clone, Default)]
struct Shop {
    book: Arc<Mutex<Book>>,
    /// Questions that wait for somebody at the counter, the oldest first.
    counter: Arc<Mutex<VecDeque<oneshot::Sender<Consent>>>>,
}

impl Shop {
    /// Change the book, and write it whole.
    fn write<T>(&self, change: impl FnOnce(&mut Book) -> T) -> Result<T, std::io::Error> {
        let mut book = self.book.lock().unwrap_or_else(PoisonError::into_inner);
        let done = change(&mut book);
        std::fs::write("coffee_line.new", serde_json::to_vec(&*book)?)?;
        std::fs::rename("coffee_line.new", FILE)?;
        Ok(done)
    }

    fn does(&self, tool: &str, args: &Value) -> Result<End, std::io::Error> {
        let done = |what: Value| End::Done(what.to_string());
        match tool {
            "menu" => Ok(done(json!(MENU))),
            "add_item" => {
                let name = args.get("item").and_then(Value::as_str).unwrap_or_default();
                let Some((item, price)) = MENU.iter().find(|(item, _)| *item == name) else {
                    return Ok(End::NotRun(format!("There is no `{name}` on the menu.")));
                };
                let cents = self.write(|book| {
                    book.cents += price;
                    book.cents
                })?;
                Ok(done(json!({"added": item, "total_cents": cents})))
            }
            // Only the total that somebody agreed to is charged.
            _ => self.write(|book| {
                let agreed = args.get("total_cents").and_then(Value::as_u64);
                if book.paid || agreed != Some(book.cents) {
                    let (cents, paid) = (book.cents, book.paid);
                    return End::NotRun(format!("The total is {cents} cents, paid: {paid}."));
                }
                book.paid = true;
                done(json!({"paid_cents": book.cents}))
            }),
        }
    }
}

impl Desk for Shop {
    fn tools(&self) -> Vec<(ToolDefinition, Kind)> {
        // What changes the order goes one after the other, and is done again only on purpose.
        let changes = |approval| Kind {
            lane: Some("order".into()),
            keyed: true,
            limit: Some(Duration::from_secs(25)),
            answer_within: Some(Duration::from_secs(120)),
            ..Kind::changes(approval)
        };
        let menu = "What the shop sells, in cents.";
        let add = "Add one item of the menu to the order. One call adds exactly one.";
        let pay = "Charge the caller for the whole order, once they agreed to its total.";
        let cents = json!({"total_cents": {"type": "integer"}});
        let (add_item, charge) = (changes(Approval::NotNeeded), changes(Approval::Needed));
        let tools = [
            ("menu", menu, json!({}), Kind::reads()),
            (
                "add_item",
                add,
                json!({"item": {"type": "string"}}),
                add_item,
            ),
            ("pay", pay, cents, charge),
        ];
        let tool = |(name, about, fields, kind): (&str, &str, Value, Kind)| {
            let names: Vec<_> = fields.as_object()?.keys().collect();
            let schema = json!({"type": "object", "properties": fields, "required": names});
            Some((
                ToolDefinition::new(name.try_into().ok()?, about, schema),
                kind,
            ))
        };
        tools.into_iter().filter_map(tool).collect()
    }

    fn run(&mut self, permit: Permit) -> BoxFuture<'static, End> {
        let shop = self.clone();
        let work = async move {
            // A till takes its time.
            tokio::time::sleep(Duration::from_secs(2)).await;
            let done = shop.does(permit.tool(), permit.args());
            done.unwrap_or_else(|error| End::Unknown(error.to_string()))
        };
        work.boxed()
    }

    fn ask(&mut self, call: &Step) -> BoxFuture<'static, Consent> {
        println!(
            "COUNTER: `{}` {}? y, or n and why",
            call.tool(),
            call.args()
        );
        let (sender, answer) = oneshot::channel();
        let mut waiting = self.counter.lock().unwrap_or_else(PoisonError::into_inner);
        waiting.push_back(sender);
        async { answer.await.unwrap_or(Consent::Unanswered) }.boxed()
    }

    fn save(&mut self, steps: Vec<Step>) -> Result<(), Box<dyn Error + Send + Sync>> {
        let steps = steps.into_iter().map(|step| (step.id(), step));
        Ok(self.write(|book| book.calls.extend(steps))?)
    }

    fn unconfirmed(&mut self, call: &Step) {
        println!("COUNTER: tell the caller: {} {:?}", call.tool(), call.end());
    }
}

fn machine(briefing: &Briefing) -> GeminiLive {
    let instructions = "You take orders for a coffee shop on the phone. Say only what a tool \
        returned. Say the total and ask before you call pay.";
    let setup = LiveSetup {
        model: "gemini-2.5-flash-native-audio-latest".into(),
        instructions: briefing.instructions(instructions),
        tools: briefing.tools.clone(),
        ..LiveSetup::default()
    };
    GeminiLive::new(setup)
        .with_resumption(true)
        .invalidate_on_gap()
}

/// What somebody at the counter typed.
fn answers(shop: &Shop, line: &str) {
    let mut waiting = shop.counter.lock().unwrap_or_else(PoisonError::into_inner);
    let consent = match line.strip_prefix('n') {
        _ if line == "y" => Consent::Granted,
        Some(why) => Consent::Declined(format!("The counter said no.{why}")),
        None => return println!("COUNTER: y, n and why, stop or bye"),
    };
    // One that was called off meanwhile takes no answer.
    while let Some(asked) = waiting.pop_front() {
        if asked.send(consent.clone()).is_ok() {
            break;
        }
    }
}

#[tokio::main]
async fn main() -> Result<()> {
    let (clip, out) = live_voice::files("coffee_line");
    let config = GeminiConfig::from_env()?;
    let sockets = Sockets::new(TungsteniteClient::new());
    let shop = Shop::default();
    if let Ok(kept) = std::fs::read(FILE) {
        let kept = serde_json::from_slice(&kept)?;
        *shop.book.lock().unwrap_or_else(PoisonError::into_inner) = kept;
    }
    let kept: Vec<Step> = shop.write(|book| book.calls.values().cloned().collect())?;
    let (clock, dial) = (Instant::now(), config.live_socket()?);
    let mut host = Host::open(shop.clone(), kept, clock.now(), |briefing| {
        LinkSession::open(machine(&briefing), &sockets, dial)
    });
    let rate = host.machine().input_format().rate();
    let mut microphone = Source::open(&clip, rate, rate as usize / 10)?;
    let mut speaker = Sink::open(&out, host.machine().output_format().rate())?;
    let mut typed = BufReader::new(tokio::io::stdin()).lines();
    let (mut listens, mut ready, mut over, mut failed) = (true, false, false, 0);
    let mut next = clock.now();
    loop {
        let event = tokio::select! {
            biased;
            () = clock.wait_until(next) => {
                next += Duration::from_millis(100);
                let audio = microphone.next()?.into_iter().flat_map(i16::to_le_bytes);
                let audio: Vec<u8> = audio.collect();
                if ready {
                    host.media(clock.now(), LiveMedia::Audio(audio.into()))?;
                }
                continue;
            }
            line = typed.next_line(), if listens => {
                match line?.as_deref().map(str::trim) {
                    None => listens = false,
                    Some("stop") => host.stop(clock.now()),
                    Some("bye") => {
                        over = true;
                        host.stop(clock.now());
                        host.control(clock.now(), LiveControl::Close)?;
                    }
                    Some(line) => answers(&shop, line),
                }
                continue;
            }
            event = host.event(&clock) => event,
        };
        match event {
            Ok(Some(LiveEvent::Ready { .. })) => (ready, failed) = (true, 0),
            Ok(Some(LiveEvent::Audio(chunk))) => speaker.play(&chunk.data)?,
            Ok(Some(LiveEvent::PersonStarted { .. })) => speaker.hush()?,
            Ok(Some(_)) => {}
            Ok(None) | Err(HostError::Link(_)) if over || failed == 8 => break,
            // The model goes on where it was, and hears what it may have missed.
            Ok(None) | Err(HostError::Link(_)) => {
                (ready, failed) = (false, failed + 1);
                tokio::time::sleep(Duration::from_millis(250 << failed)).await;
                let dial = config.live_socket()?;
                host.reconnect(clock.now(), |last, briefing| {
                    LinkSession::open(last.for_reconnect(&briefing.facts), &sockets, dial)
                });
            }
            Err(error) => return Err(error.into()),
        }
    }
    // A till that never answers does not hold the program up for ever.
    let left = Duration::from_secs(60);
    if let Ok(finished) = tokio::time::timeout(left, host.finish(&clock)).await {
        finished?;
    }
    for call in host.calls().unknown() {
        println!(
            "COUNTER: look whether this was done: {} {}",
            call.tool(),
            call.args()
        );
    }
    speaker.finish()
}
