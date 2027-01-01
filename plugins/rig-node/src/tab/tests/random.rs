//! Random use of the page in the Firefox that is installed, with two agents here and
//! one on another machine. `web/random.js` does what a person could, by a seed, and
//! says after each step which rule does not hold.

use rig_harness::prelude::{AgentId, AgentTitle, App, Conversation, With, World, spawn_root};
use rig_harness::rig_core::Model;
use rig_harness::rig_core::completion::Message;
use rig_harness::rig_core::conversation::Conversation as Saved;
use rig_harness_test_support::{connect, reply};
use rig_nodes::{Op, Request, RowKind, Target};
use tokio::runtime::Runtime;

use super::doors::{number, shrink, size};
use super::*;
use crate::companion::tests::{Other, other};

const PAIRING: &str = "pairing-of-the-tablet";

/// The laptop with its tab, and the tablet.
struct Desk {
    laptop: Running,
    tablet: Other,
    node: PairedNode,
    reach: Reach,
    home: PathBuf,
    web: Option<Runtime>,
    tab: Tab,
    /// The agents by name, as the page's side names them.
    agents: Vec<(&'static str, Target)>,
    _dir: tempfile::TempDir,
}

/// Names the agent `id`, and gives it a past.
fn furnish(app: &mut App, id: &str, name: &str) {
    let said = (0..40).flat_map(|at| {
        [
            Message::user(format!("old question {at} to {name}")),
            Message::assistant(format!("read of {name}: {}", "old words. ".repeat(20))),
        ]
    });
    let past = Conversation(Saved::from_messages(said));
    let world: &mut World = app.world_mut();
    let mut all = world.query_filtered::<(rig_harness::prelude::Entity, &AgentId), With<rig_harness::prelude::Agent>>();
    let found = all.iter(world).find(|(_, agent)| agent.0 == id);
    let agent = need(found.map(|(agent, _)| agent), "no agent");
    let title = AgentTitle(name.to_owned());
    world.entity_mut(agent).insert((title, past));
}

impl Desk {
    fn open() -> Self {
        let dir = need(tempfile::tempdir().ok(), "no directory");
        let home = dir.path().join("node");
        let runs = Runs::default();
        let answers = |name: &str| -> Vec<String> {
            let all = (0..2000).map(|at| format!("read of {name}: answer {at}"));
            all.collect()
        };
        let model = |name: &str| Model::from_stream_turns(answers(name).iter().map(|it| reply(it)));
        let store = MemoryStore::default();
        let mut laptop = Running::start(&store, &model("anna"), &runs);
        let runtime = laptop.runtime.handle().clone();
        let id = {
            let node = runtime.block_on(PairedNode::open(&home, "laptop"));
            let node = need(node.ok(), "no node");
            runtime.block_on(node.close());
            node.id()
        };
        let client = laptop.called(&id);
        let (book, own) = (home.clone(), id.clone());
        let names = answers("tom");
        let names: Vec<&str> = names.iter().map(String::as_str).collect();
        let stands = move || {
            let peers = fs::read_to_string(book.join("self/peers"));
            peers.is_ok_and(|peers| peers.contains(PAIRING))
        };
        let (mut tablet, reach) = other(
            (own, PAIRING.to_owned()),
            client,
            runtime.clone(),
            &names,
            stands,
        );
        let pin = json!([["tablet", {
            "id": tablet.target.node, "pairing": PAIRING, "added": "2027-01-01", "complete": true,
        }]]);
        assert!(fs::write(home.join("self/peers"), pin.to_string()).is_ok());
        let node = runtime.block_on(PairedNode::open(&home, "laptop"));
        let node = need(node.ok(), "no node");

        let bruno = need(connect(&model("bruno")), "no model");
        spawn_root(laptop.app.world_mut(), (AgentId("bruno".to_owned()), bruno));
        let first = laptop.agent.clone();
        furnish(&mut laptop.app, &first, "anna");
        furnish(&mut laptop.app, "bruno", "bruno");
        let far = tablet.target.agent.clone();
        furnish(&mut tablet.running.app, &far, "tom");
        let target = |node: &str, agent: &str| Target {
            node: node.to_owned(),
            session: "session".to_owned(),
            agent: agent.to_owned(),
        };
        let agents = vec![
            ("anna", target(&id, &first)),
            ("bruno", target(&id, "bruno")),
            ("tom", target(PAIRING, &far)),
        ];
        let (web, tab) = super::hands::open(&home, &node, &reach);
        Self {
            laptop,
            tablet,
            node,
            reach,
            home,
            web: Some(web),
            tab,
            agents,
            _dir: dir,
        }
    }

    fn update(&mut self) {
        self.laptop.app.update();
        self.tablet.running.app.update();
    }

    /// What was said to each agent, and the words of the person that Rig keeps.
    fn state(&mut self) -> Value {
        let mut said = serde_json::Map::new();
        for (name, target) in self.agents.clone() {
            let far = target.node == PAIRING;
            let (client, node) = match far {
                true => (
                    self.tablet.running.client(),
                    self.tablet.target.node.clone(),
                ),
                false => (self.laptop.client(), target.node.clone()),
            };
            let op = Op::Read { after: None };
            let request = Request {
                target: Target {
                    node: node.clone(),
                    ..target
                },
                op,
            };
            let asked = async move { client.request(node, request).await };
            let asked = self.laptop.runtime.spawn(asked);
            while !asked.is_finished() {
                self.update();
                std::thread::sleep(Duration::from_micros(200));
            }
            let reply = self.laptop.runtime.block_on(asked);
            let Ok(Reply::Snapshot { rows, .. }) = reply else {
                continue;
            };
            let kinds = [RowKind::User, RowKind::Waiting, RowKind::Kept];
            let mine = rows.iter().filter(|row| kinds.contains(&row.kind));
            let mine: Vec<&str> = mine
                .map(|row| row.text.as_str())
                .filter(|text| !text.starts_with("old question"))
                .collect();
            said.insert(name.to_owned(), json!(mine));
        }
        let words = match self.web {
            Some(_) => json!(self.tab.lock().page.desk()),
            None => {
                let kept = fs::read(self.home.join("tab")).unwrap_or_default();
                let kept: Value = serde_json::from_slice(&kept).unwrap_or_default();
                kept.get("desk").cloned().unwrap_or_default()
            }
        };
        let words = words.get("all").cloned().unwrap_or_default();
        let inner = self.tab.lock();
        let keys = self.agents.iter().filter_map(|(name, target)| {
            let key = inner.page.key(target)?;
            Some(((*name).to_owned(), json!(key)))
        });
        let keys: serde_json::Map<_, _> = keys.collect();
        json!({"said": said, "words": words, "keys": keys})
    }

    fn file(&self) -> Value {
        json!(need(self.tab.invite().ok(), "no file"))
    }

    fn does(&mut self, what: &str) -> Value {
        match what {
            "state" => return self.state(),
            "more" => return self.file(),
            "built-in" => {
                assert!(self.tab.built_in().is_ok());
                return self.file();
            }
            "inside" => {
                let used = read(&self.home.join("page-used")).map(|files| digest(&files));
                let kept = fs::metadata(self.home.join("tab")).map_or(0, |it| it.len());
                return json!({"used": used, "kept": kept, "memory": size().0});
            }
            "down" | "killed" => {
                if what == "down" {
                    self.tab.keep();
                }
                if let Some(web) = self.web.take() {
                    web.shutdown_timeout(Duration::from_secs(2));
                }
            }
            "up" => {
                let (web, tab) = super::hands::open(&self.home, &self.node, &self.reach);
                (self.web, self.tab) = (Some(web), tab);
            }
            "remove" => {
                assert!(self.node.unpair("tablet").is_ok());
            }
            _ => return json!("unknown"),
        }
        Value::Null
    }
}

/// Plays the steps `only` of `seed`, or all. What it says, and what went wrong.
fn play(seed: u64, only: Option<&[u64]>) -> (Vec<String>, Option<String>) {
    let args = [seed.to_string(), json!(only).to_string()];
    run("random.js", &args, Duration::from_secs(300))
}

/// Runs the program `script` of `web/` on a desk of its own.
#[allow(
    clippy::disallowed_methods,
    reason = "a test starts a program that no session owns"
)]
fn run(script: &str, args: &[String], limit: Duration) -> (Vec<String>, Option<String>) {
    let mut desk = Desk::open();
    let page = desk.home.join("page");
    assert!(fs::create_dir(&page).is_ok());
    let file = need(desk.tab.invite().ok(), "no file");
    let child = Command::new("node")
        .arg(format!("{}/web/{script}", env!("CARGO_MANIFEST_DIR")))
        .args([&file, &page])
        .args(args)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn();
    let mut child = need(child.ok(), "no Node.js");
    let output = BufReader::new(need(child.stdout.take(), "no output"));
    let (send, lines) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        for line in output.lines().map_while(Result::ok) {
            let _ = send.send(line);
        }
    });
    let (began, mut said) = (Instant::now(), Vec::new());
    loop {
        desk.update();
        while let Ok(line) = lines.try_recv() {
            let Some(what) = line.strip_prefix("ASK ") else {
                said.push(line);
                continue;
            };
            let answer = desk.does(what);
            let input = child.stdin.as_mut();
            let _ = input.map(|input| writeln!(input, "{answer}"));
        }
        if let Ok(Some(_)) = child.try_wait() {
            break;
        }
        if began.elapsed() > limit {
            let _ = child.kill();
            said.push("WRONG it took too long".to_owned());
        }
        std::thread::sleep(Duration::from_millis(1));
    }
    said.extend(lines.try_iter());
    let wrong = said.iter().find(|line| line.starts_with("WRONG")).cloned();
    let over = said.iter().any(|line| line == "OVER");
    (
        said,
        wrong.or_else(|| (!over).then(|| "WRONG it did not end".to_owned())),
    )
}

#[test]
#[ignore = "needs Node.js, Firefox, an X server and python3-xlib. Plays COUNT from SEED"]
fn whatever_a_person_does_the_rules_hold() {
    let (seed, count) = (number("SEED", 1), number("COUNT", 3));
    let limit = Duration::from_secs(60 * number("MINUTES", 50));
    let (began, mut found, mut played) = (Instant::now(), Vec::new(), 0);
    let mut done: BTreeMap<String, usize> = BTreeMap::new();
    for seed in seed..seed + count {
        if began.elapsed() > limit {
            break;
        }
        let (said, wrong) = play(seed, None);
        played += 1;
        for line in said.iter().filter_map(|line| line.strip_prefix("did ")) {
            let what = line.split(' ').nth(1).unwrap_or_default();
            *done.entry(what.to_owned()).or_default() += 1;
        }
        let Some(why) = wrong else { continue };
        println!("FOUND seed {seed}: {why}");
        for line in &said {
            println!("    {line:.400}");
        }
        found.push(format!("{seed}: {why}"));
        // The first few are looked at more closely.
        if found.len() > number("SHRINK", 3) as usize {
            continue;
        }
        let again = (0..3).filter(|_| play(seed, None).1.is_some()).count();
        println!("  again: {again} of 3");
        if again < 3 {
            continue;
        }
        let steps = said.iter().filter(|line| line.starts_with("did ")).count() as u64;
        let few = shrink((0..steps).collect(), Duration::from_secs(360), |few| {
            let (_, now) = play(seed, Some(few));
            let kind = |why: &str| why.split(' ').take(2).collect::<Vec<_>>().join(" ");
            now.is_some_and(|now| kind(&now) == kind(&why))
        });
        let (said, why) = play(seed, Some(&few));
        println!("  smallest: {few:?}: {why:?}");
        for line in &said {
            println!("      {line:.400}");
        }
    }
    let (memory, files) = size();
    println!(
        "played {played} from seed {seed}, {} failed. {memory} MB, {files} files",
        found.len()
    );
    println!("steps: {done:?}");
    assert!(found.is_empty(), "{found:#?}");
}

#[test]
#[ignore = "needs Node.js, Firefox, an X server and python3-xlib. MODE for MINUTES from SEED"]
fn firefox_takes_what_comes_through_its_doors() {
    let (seed, minutes) = (number("SEED", 1), number("MINUTES", 1));
    let mode = std::env::var("MODE").unwrap_or_else(|_| "tells".to_owned());
    let limit = Duration::from_secs(60 * (minutes + 10));
    let (began, mut seed, mut all) = (Instant::now(), seed, Vec::new());
    loop {
        let args = [seed.to_string(), minutes.to_string(), mode.clone()];
        let (said, wrong) = run("doors.js", &args, limit);
        for line in &said {
            println!("{line:.1600}");
        }
        all.extend(wrong);
        // What is told comes in slices, each with programs of its own.
        let next = said
            .iter()
            .find_map(|line| line.strip_prefix("NEXT ")?.parse().ok());
        let is_over = began.elapsed() > Duration::from_secs(60 * minutes);
        match next.filter(|_| !is_over) {
            Some(next) => seed = next,
            None => break,
        }
    }
    println!("until seed {seed}");
    assert_eq!(all, Vec::<String>::new());
}
