//! The page itself, in the client without an engine, over a link to a session.

use crate::nodes::Network;
use crate::{Trial, many, trial};
use anyhow::{Context, Result, ensure};
use rig_nodes::{Lost, Page};
use rig_nodes_conformance::World;
use serde_json::{Value, json};
use std::io::{BufRead, BufReader, Write};
use std::process::{Child, ChildStdin, Command, Stdio};
use std::sync::mpsc::{Receiver, channel};
use std::time::{Duration, Instant};

/// The program of the page, and what stands between it and the links.
struct Window {
    child: Child,
    input: ChildStdin,
    lines: Receiver<Value>,
    page: Page,
    asked: u64,
}

impl Drop for Window {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

impl Window {
    #[allow(
        clippy::disallowed_methods,
        reason = "a test starts a program that no session owns"
    )]
    fn open(page: Page) -> Result<Self> {
        let serve = concat!(env!("CARGO_MANIFEST_DIR"), "/web/serve.js");
        let mut child = Command::new("node")
            .args([serve, "plain"])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .spawn()?;
        let input = child.stdin.take().context("no input")?;
        let output = BufReader::new(child.stdout.take().context("no output")?);
        let (send, lines) = channel();
        std::thread::spawn(move || {
            for line in output.lines().map_while(Result::ok) {
                let line = serde_json::from_str(&line).unwrap_or_default();
                if send.send(line).is_err() {
                    return;
                }
            }
        });
        Ok(Self {
            child,
            input,
            lines,
            page,
            asked: 0,
        })
    }

    fn say(&mut self, what: &Value) -> Result<()> {
        writeln!(self.input, "{what}")?;
        Ok(self.input.flush()?)
    }

    /// Has the page do `what`, and hears what it asks for meanwhile.
    fn ask(&mut self, mut what: Value) -> Result<Value> {
        self.asked += 1;
        if let Some(what) = what.as_object_mut() {
            what.insert("id".into(), self.asked.into());
        }
        self.say(&what)?;
        loop {
            let line = self.lines.recv_timeout(Duration::from_secs(60))?;
            if let Some(all) = line.get("all") {
                let all = json!({"all": all, "tell": self.page.all()});
                self.say(&all)?;
            } else if let Some(asked) = line.get("asked") {
                let action = serde_json::from_value(asked.clone())?;
                let id = uuid::Uuid::new_v4().to_string();
                ensure!(self.page.act(action, id), "it may not ask for {asked}");
            } else if line.get("id") == Some(&json!(self.asked)) {
                let value = line.get("value").cloned();
                return value.with_context(|| format!("{what}: {line}"));
            }
        }
    }

    /// Lets everything pass once. `lose` is how many receipts of messages get
    /// lost on the way.
    fn step(&mut self, network: &Network, lose: &mut usize) -> Result<String> {
        self.ask(json!({"do": "step"}))?;
        self.page.round();
        loop {
            let asks = self.page.asks();
            if asks.is_empty() {
                break;
            }
            for asked in asks {
                let mut reply = network.send("laptop", asked.clone()).ok_or(Lost::Unknown);
                if !asked.op.reads() && *lose > 0 {
                    *lose -= 1;
                    reply = Err(Lost::Unknown);
                }
                self.page.take(&asked, reply);
            }
        }
        let told = self.page.tells();
        self.say(&json!({"tell": told}))?;
        self.ask(json!({"do": "step"}))?;
        let screen = self.ask(json!({"do": "screen"}))?;
        let readable = screen.get("readable").and_then(Value::as_array);
        let lines = readable.into_iter().flatten().filter_map(Value::as_str);
        Ok(lines.collect::<Vec<_>>().join("\n"))
    }

    fn until(
        &mut self,
        network: &Network,
        lose: &mut usize,
        holds: impl Fn(&str) -> bool,
    ) -> Result<String> {
        let began = Instant::now();
        loop {
            let seen = self.step(network, lose)?;
            if holds(&seen) {
                return Ok(seen);
            }
            ensure!(began.elapsed() < Duration::from_secs(20), "it shows {seen}");
        }
    }
}

/// A person writes to an agent of another machine. The receipt is lost, and the
/// tool runs once all the same.
fn through_the_page(trial: &mut Trial, world: &World) -> Result<usize> {
    let network = trial.network.as_mut().context("no network")?;
    for node in ["laptop", "server"] {
        network.start(node, &["deploy".into()])?;
    }
    for name in ["a", "b"] {
        network.add(world, &many::agent(name))?;
    }
    let target = network.target(&many::agent("a")).context("no agent")?;
    let (writes, _) = network.watch("server").context("no session")?;
    let mut page = Page::default();
    page.machines(vec![(target.node.clone(), "server".to_owned())]);
    let mut window = Window::open(page)?;
    window.ask(json!({"do": "start"}))?;
    let mut lose = 1;
    window.until(network, &mut lose, |seen| seen.matches("idle").count() == 2)?;
    let key = window.page.key(&target).context("it is not listed")?;
    let show = serde_json::from_value(json!({"t": "show", "target": key}))?;
    ensure!(window.page.act(show, String::new()));
    window.step(network, &mut lose)?;
    let text = world.token("said a");
    window.ask(json!({"do": "write", "text": text}))?;
    window.ask(json!({"do": "enter"}))?;
    let seen = window.until(network, &mut lose, |seen| {
        seen.contains(&text) && seen.contains(", done") && !seen.contains("the link was lost")
    })?;
    ensure!(lose == 0, "no receipt was lost");
    ensure!(seen.matches(&text).count() == 1, "it shows {seen}");
    Ok(writes.made())
}

#[test]
#[ignore = "needs Node.js"]
fn the_page_shows_and_drives_an_agent_elsewhere() {
    let story = many::story();
    let world = World::new(&story, 1);
    let mut trial = trial(&world);
    let made = through_the_page(&mut trial, &world);
    assert!(matches!(made, Ok(1)), "{made:?}");
}
