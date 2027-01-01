use std::io::{BufRead, BufReader, Read, Write};
use std::net::TcpStream;
use std::process::{Command, Stdio};

use rig_harness_test_support::MemoryStore;

use super::*;
use crate::tests::{Running, Runs, calling, need, submit};

mod hands;

/// A session, and the tab of its machine. Nothing of it is the user's own.
pub(crate) struct Seat {
    pub(crate) store: MemoryStore,
    pub(crate) node: PairedNode,
    pub(crate) running: Running,
    pub(crate) tab: Tab,
    pub(crate) dir: tempfile::TempDir,
}

pub(crate) fn seat() -> Seat {
    let dir = need(tempfile::tempdir().ok(), "no directory");
    let (model, runs) = (calling("work"), Runs::default());
    let store = MemoryStore::default();
    let mut running = Running::start(&store, &model, &runs);
    let home = dir.path().join("node");
    let node = running.runtime.block_on(PairedNode::open(&home, "test"));
    let node = need(node.ok(), "no node");
    let client = running.called(&node.id());
    let runtime = running.runtime.handle();
    let reach = Reach::new(node.clone(), client, runtime.clone());
    let tab = Tab::open(home, node.clone(), reach, runtime, Choice::default());
    let tab = need(tab.ok(), "no tab");
    Seat {
        store,
        node,
        running,
        tab,
        dir,
    }
}

impl Seat {
    fn host(&self) -> String {
        self.tab.lock().host.clone()
    }

    /// What a request with these headers gets: the status and the body.
    fn ask(&self, head: &str, headers: &[(&str, &str)], body: &str) -> (u16, String) {
        let host = self.host();
        let mut text = format!("{head} HTTP/1.1\r\n");
        let given = headers.iter().any(|(name, _)| *name == "host");
        let own = [("host", host.as_str())];
        for (name, value) in own.iter().filter(|_| !given).chain(headers) {
            text += &format!("{name}: {value}\r\n");
        }
        text += &format!(
            "content-length: {}\r\nconnection: close\r\n\r\n{body}",
            body.len()
        );
        let mut stream = need(TcpStream::connect(&host).ok(), "nobody listens");
        assert!(
            stream
                .set_read_timeout(Some(Duration::from_secs(5)))
                .is_ok()
        );
        assert!(stream.write_all(text.as_bytes()).is_ok());
        let mut answer = String::new();
        let _ = stream.read_to_string(&mut answer);
        let status = answer.split(' ').nth(1).and_then(|it| it.parse().ok());
        let body = answer
            .split_once("\r\n\r\n")
            .map(|(_, body)| body.to_owned());
        (status.unwrap_or_default(), body.unwrap_or_default())
    }

    /// The same, as a page of this address would.
    fn own(&self, path: &str, token: Option<&str>, body: &Value) -> (u16, Value) {
        let origin = format!("http://{}", self.host());
        let mut headers = vec![("origin", origin.as_str())];
        headers.extend(token.map(|token| ("x-rig-token", token)));
        let (status, body) = self.ask(&format!("POST {path}"), &headers, &body.to_string());
        (status, serde_json::from_str(&body).unwrap_or_default())
    }

    fn code(&self) -> (String, PathBuf) {
        let file = need(self.tab.invite().ok(), "no file");
        let text = fs::read_to_string(&file).unwrap_or_default();
        let code = text
            .split("#code=")
            .nth(1)
            .and_then(|it| it.split('"').next());
        (need(code, "no code").to_owned(), file)
    }

    fn key(&self, code: &str) -> Option<String> {
        let (_, given) = self.own("/enter", None, &json!({"code": code}));
        Some(given.get("key")?.as_str()?.to_owned())
    }

    /// Lets a tab with `key` prove itself, for the address `host`.
    fn token(&self, key: &str, host: &str) -> Option<String> {
        let word = "w".repeat(64);
        let (_, theirs) = self.own("/hello", None, &json!({"word": word}));
        let other = theirs.get("other")?.as_str()?;
        let mac = |who: &str| {
            let mut mac = Hmac::<Sha256>::new_from_slice(key.as_bytes()).ok()?;
            for part in [who, host, &word, other] {
                mac.update(part.as_bytes());
                mac.update(&[0]);
            }
            Some(hex(&mac.finalize().into_bytes()))
        };
        // Theirs comes first, and is no proof of the other side.
        let proof = theirs.get("proof")?.as_str()?;
        let right = key == self.tab.lock().kept.key.clone()? && host == self.host();
        assert_eq!(mac("rig")? == proof, right);
        let said = |proof: &str| json!({"word": word, "other": other, "proof": proof});
        let (_, given) = self.own("/prove", None, &said(&mac("tab")?));
        let token = given.get("token")?.as_str()?.to_owned();
        // The same words are good for nothing after that.
        assert_eq!(self.own("/prove", None, &said(&mac("tab")?)).0, 403);
        Some(token)
    }
}

fn mode(path: &Path) -> u32 {
    fs::metadata(path).map_or(0, |it| it.permissions().mode() & 0o777)
}

#[test]
fn a_code_is_private_and_works_once_and_for_a_minute() {
    let seat = seat();
    let (code, file) = seat.code();
    assert_eq!(mode(&file), 0o600);
    assert_eq!(file.parent().map(mode), Some(0o700));
    assert_eq!(mode(&seat.dir.path().join("node/tab")), 0o600);
    assert_eq!(seat.key("0"), None);
    let key = seat.key(&code);
    assert!(key.is_some() && !file.exists());
    assert_eq!(seat.key(&code), None, "twice");

    let (late, file) = seat.code();
    if let Some(code) = &mut seat.tab.lock().code {
        code.until = Instant::now();
    }
    assert_eq!(seat.key(&late), None, "too late");
    let began = Instant::now();
    while file.exists() && began.elapsed() < Duration::from_secs(5) {
        std::thread::sleep(Duration::from_millis(20));
    }
    assert!(!file.exists(), "its file stays");
    // The last one counts, and the one before is of no use.
    let (old, file) = seat.code();
    let (new, _) = seat.code();
    assert!(!file.exists());
    assert_eq!(seat.key(&old), None);
    assert!(seat.key(&new).is_some_and(|new| Some(new) != key));
}

#[test]
fn both_sides_prove_themselves_and_only_for_this_address() {
    let seat = seat();
    let key = need(seat.key(&seat.code().0), "no key");
    let host = seat.host();
    assert_eq!(seat.token(&"0".repeat(64), &host), None, "another key");
    // What a program on another port passes on between the two.
    assert_eq!(seat.token(&key, "127.0.0.1:1"), None, "another address");
    let first = need(seat.token(&key, &host), "no token");
    assert_eq!(seat.own("/say", Some(&first), &json!([])).0, 200);
    let second = need(seat.token(&key, &host), "no token");
    assert_eq!(
        seat.own("/say", Some(&first), &json!([])).0,
        403,
        "the older tab"
    );
    assert_eq!(seat.own("/say", Some(&second), &json!([])).0, 200);
    // `rig node open` ends the key too.
    assert!(seat.key(&seat.code().0).is_some());
    assert_eq!(seat.own("/say", Some(&second), &json!([])).0, 403);
    assert_eq!(seat.token(&key, &host), None);
}

#[test]
fn strangers_are_turned_away_each_for_its_own_reason() {
    let seat = seat();
    let key = need(seat.key(&seat.code().0), "no key");
    let token = need(seat.token(&key, &seat.host()), "no token");
    let origin = format!("http://{}", seat.host());
    let port = seat.tab.lock().kept.port;
    let pointed = format!("evil.example:{port}");
    let guessed = format!("v{}.localhost:{port}", "0".repeat(32));
    let wrong = "0".repeat(64);
    let own = ("origin", origin.as_str());
    let has = ("x-rig-token", token.as_str());
    let post = "POST /say";
    for (who, head, headers, status) in [
        ("without a token", post, vec![own], 403),
        (
            "a wrong token",
            post,
            vec![own, ("x-rig-token", &*wrong)],
            403,
        ),
        (
            "a name that points here",
            post,
            vec![own, has, ("host", &*pointed)],
            421,
        ),
        (
            "another address",
            post,
            vec![("origin", "http://127.0.0.1:1"), has],
            403,
        ),
        ("a frame", post, vec![("origin", "null"), has], 403),
        ("nobody says from where", post, vec![has], 403),
        (
            "news from elsewhere",
            "GET /news",
            vec![("sec-fetch-site", "cross-site"), has],
            403,
        ),
        (
            "news without a token",
            "GET /news",
            vec![("sec-fetch-site", "same-origin")],
            403,
        ),
        (
            "a code from elsewhere",
            "POST /enter",
            vec![("origin", "http://evil.example")],
            403,
        ),
        (
            "a version by guess",
            "GET /index.html",
            vec![("host", &*guessed)],
            421,
        ),
        ("a file of the disk", "GET /../tab", vec![own, has], 404),
        ("the tab itself", post, vec![own, has], 200),
    ] {
        assert_eq!(seat.ask(head, &headers, "[]").0, status, "{who}");
    }
    let (status, page) = seat.ask("GET /", &[], "");
    assert!(status == 200 && !page.contains(&token) && !page.contains(&key));
}

/// The address is the same after a restart, and another if it is taken.
#[test]
fn the_tab_is_found_again_and_drafts_with_it() {
    let seat = seat();
    let home = seat.dir.path().join("node");
    let port = seat.tab.lock().kept.port;
    let half = Words {
        draft: "half".to_owned(),
        ..Words::default()
    };
    let words = BTreeMap::from([("k1".to_owned(), half)]);
    {
        let mut inner = seat.tab.lock();
        inner.page.remember(words.clone());
        inner.kept.words = words.clone();
        assert!(inner.save().is_ok());
    }
    let runtime = seat.running.runtime.handle();
    let other = need(tempfile::tempdir().ok(), "no directory");
    let other = other.path().join("node");
    let node = seat.running.runtime.block_on(PairedNode::open(&other, "b"));
    let node = need(node.ok(), "no node");
    assert!(fs::copy(home.join("tab"), other.join("tab")).is_ok());
    let reach = Reach::new(node.clone(), seat.running.client(), runtime.clone());
    let tab = need(
        Tab::open(other, node, reach, runtime, Choice::default()).ok(),
        "no tab",
    );
    let inner = tab.lock();
    assert_ne!(inner.kept.port, port, "it is taken by the first");
    assert_eq!(inner.page.words(), words);
}

/// What the person changed to is what every tab opens, whatever is in the
/// folder by then, and the one before it is kept.
#[test]
fn the_page_in_use_is_kept_with_the_one_before() {
    let seat = seat();
    let mut inner = seat.tab.lock();
    let built_in = digest(&shipped());
    let change = |inner: &mut Inner, text: &str| {
        let mut files = shipped();
        files.insert("style.css".to_owned(), text.as_bytes().to_vec());
        let digest = digest(&files);
        assert!(inner.add(files).is_ok() && inner.adopt(&digest).is_ok());
        digest
    };
    let kept = |inner: &Inner| USED.map(|name| read(&inner.home.join(name)).map(|it| digest(&it)));
    assert_eq!(kept(&inner), [None, None]);
    let one = change(&mut inner, "one");
    assert_eq!(kept(&inner), [Some(one.clone()), Some(built_in.clone())]);
    let two = change(&mut inner, "two");
    assert_eq!(kept(&inner), [Some(two.clone()), Some(one.clone())]);
    // It fails, and the tab goes back.
    assert!(inner.adopt(&one).is_ok());
    assert_eq!(kept(&inner), [Some(one.clone()), Some(two)]);
    assert!(inner.adopt("unknown").is_err());
    assert!(inner.add(shipped()).is_ok() && inner.adopt(&built_in).is_ok());
    assert_eq!(kept(&inner), [None, Some(one)]);

    // `rig node open --built-in` needs no tab for it.
    assert!(inner.add(shipped()).is_ok());
    let three = change(&mut inner, "three");
    inner.versions.clear();
    drop(inner);
    assert!(seat.tab.built_in().is_ok());
    let mut inner = seat.tab.lock();
    assert_eq!(kept(&inner), [None, Some(three.clone())]);
    assert_eq!(inner.refused, Some(three.clone()));
    // A tab opens the first of these.
    let (send, mut lines) = mpsc::unbounded_channel();
    inner.news = Some(send);
    assert!(inner.pages().is_ok());
    let told = need(lines.try_recv().ok(), "nothing is told");
    let told: Value = need(serde_json::from_str(&told).ok(), "no JSON");
    let list = told.pointer("/list").and_then(Value::as_array);
    let list = list.into_iter().flatten();
    let list: Vec<_> = list
        .filter_map(|it| it.pointer("/digest")?.as_str())
        .collect();
    assert_eq!(list, [&built_in, &three, &built_in]);

    // What is in the folder stays refused when an older one is too.
    inner.seen = Some(three.clone());
    inner.refuse(built_in);
    assert_eq!(inner.refused, Some(three));
}

/// A change is offered once it is written and rests, and one that failed only
/// after it was changed.
#[test]
fn an_edit_is_offered_once_it_rests_and_not_again_once_it_failed() {
    let seat = seat();
    let mut inner = seat.tab.lock();
    let (send, mut lines) = mpsc::unbounded_channel();
    inner.news = Some(send);
    let folder = inner.home.join("page");
    assert!(fs::create_dir(&folder).is_ok());
    let edit = |text: &str| assert!(fs::write(folder.join("app.js"), text).is_ok());
    let mut offers = |inner: &mut Inner| {
        assert!(inner.offer().is_ok());
        let told = std::iter::from_fn(|| lines.try_recv().ok());
        told.filter(|line| line.contains("\"offer\"")).count()
    };
    edit("half");
    assert_eq!(offers(&mut inner), 0);
    edit("whole");
    assert_eq!(offers(&mut inner), 0);
    assert_eq!((offers(&mut inner), offers(&mut inner)), (1, 0));
    inner.refused = inner.offered.take().map(|(digest, _)| digest);
    // A tab that is loaded anew is told again of what was offered, but not of this.
    assert_eq!((offers(&mut inner), offers(&mut inner)), (0, 0));
    edit("mended");
    assert_eq!((offers(&mut inner), offers(&mut inner)), (0, 1));
    // Only the last one offered is kept, beside what a tab can open.
    assert!(inner.pages().is_ok());
    let all = inner.versions.len();
    for text in ["1", "2", "3"] {
        edit(text);
        offers(&mut inner);
        assert_eq!(offers(&mut inner), 1);
    }
    assert_eq!(inner.versions.len(), all + 1);
}

/// The same bytes are offered again after a restart. What came of the offer
/// before it says nothing of this one.
#[test]
fn a_verdict_is_of_the_offer_that_was_tried_and_a_change_says_if_it_failed() {
    let seat = seat();
    let key = need(seat.key(&seat.code().0), "no key");
    let token = need(seat.token(&key, &seat.host()), "no token");
    let _lines = listen(&seat);
    let (digest, src) = {
        let mut inner = seat.tab.lock();
        let folder = inner.home.join("page");
        assert!(fs::create_dir(&folder).is_ok());
        assert!(fs::write(folder.join("app.js"), "edited").is_ok());
        assert!(inner.offer().is_ok() && inner.offer().is_ok());
        let (digest, host) = need(inner.offered.clone(), "nothing is offered");
        (digest, format!("http://{host}/index.html"))
    };
    let tried = |src: &str| {
        let said = json!([{"tried": {"digest": digest, "why": "Rig went away", "src": src}}]);
        assert_eq!(seat.own("/say", Some(&token), &said).0, 200);
        seat.tab.lock().refused.clone()
    };
    assert_eq!(tried("http://before.localhost/index.html"), None);

    // The folder of the new version cannot be made.
    let home = seat.tab.lock().home.clone();
    let change = json!([{"use": digest}]);
    assert!(fs::write(home.join("page-used.new"), "in the way").is_ok());
    let failed = |change: &Value| {
        let (_, answer) = seat.own("/say", Some(&token), change);
        answer.get("failed").is_some_and(Value::is_string)
    };
    assert!(failed(&change), "nobody is told");
    assert_eq!(USED.map(|name| home.join(name).exists()), [false, false]);
    assert!(fs::remove_file(home.join("page-used.new")).is_ok());
    assert!(!failed(&change));
    assert!(home.join(USED[0]).exists());

    assert_eq!(tried(&src), Some(digest.clone()));
}

/// A refused message is settled for the tab only once the disk has it, and that is
/// tried until it does.
#[test]
fn the_tab_keeps_a_message_until_it_is_kept_here() {
    let mut seat = seat();
    let _lines = listen(&seat);
    let target = shown(&mut seat);
    let mut inner = seat.tab.lock();
    // The file has no folder now.
    let home = std::mem::replace(&mut inner.home, seat.dir.path().join("nowhere"));
    let prompt = Action::Prompt {
        target: target.clone(),
        text: "x".repeat(70_000),
        queue: false,
        again: false,
    };
    inner.act("1".to_owned(), prompt);
    let settled = |tells: &[Tell]| tells.contains(&Tell::Settled { id: "1".to_owned() });
    assert!(!settled(&inner.tells()) && !settled(&inner.tells()));
    inner.home = home;
    assert!(settled(&inner.tells()));
    let kept = fs::read(inner.home.join("tab")).unwrap_or_default();
    let kept: Option<Kept> = serde_json::from_slice(&kept).ok();
    let words = kept.and_then(|kept| kept.words.get(&target).cloned());
    assert_eq!(words.map(|words| words.kept.len()), Some(1));
}

/// A machine that is paired with none, started again after nobody said that it
/// ends. The tab finds the same agents, with what was typed for them.
#[test]
fn a_machine_that_was_never_paired_is_the_same_after_a_restart() {
    let mut seat = seat();
    // An agent that nobody spoke with is not saved.
    seat.running.take(submit("1", "go"));
    seat.running.says("finished");
    let home = seat.dir.path().join("node");
    let _lines = listen(&seat);
    let target = shown(&mut seat);
    let draft = Action::Draft {
        target: target.clone(),
        text: "half a thought".to_owned(),
    };
    seat.tab.lock().act("1".to_owned(), draft);
    seat.tab.keep();
    let node = seat.running.app.world().resource::<crate::Node>();
    let id = node.node.clone();
    let Seat {
        store,
        node,
        running,
        tab,
        dir: _dir,
    } = seat;
    drop((running, tab, node));

    let (model, runs) = (calling("work"), Runs::default());
    let mut running = Running::start(&store, &model, &runs);
    let runtime = running.runtime.handle().clone();
    let again = runtime.block_on(PairedNode::open(&home, "another-name"));
    let again = need(again.ok(), "it does not start again");
    assert_eq!((again.id(), again.name()), (id, "test".to_owned()));
    let client = running.called(&again.id());
    // Whom the person had picked is saved by the machine's id, so the page
    // still marks the same agent.
    let picked = rig_nodes::Target {
        node: again.id(),
        session: "session".to_owned(),
        agent: running.agent.clone(),
    };
    let reach = Reach::new(again.clone(), client, runtime.clone());
    let tab = Tab::open(home, again, reach, &runtime, Choice::default());
    let tab = need(tab.ok(), "no tab");
    let world = {
        // In one go, as the tab says itself who is picked, which here is nobody.
        let mut inner = tab.lock();
        inner.page.companion(Some(picked));
        inner.page.all()
    };
    assert!(world.iter().any(|tell| matches!(
        tell,
        Tell::World { companion: Some(it), .. } if *it == target
    )));
    let words = tab.lock().page.words();
    assert_eq!(
        words.get(&target).map(|it| it.draft.as_str()),
        Some("half a thought")
    );
}

/// The page warns of an agent that it is told of and that is not in the list. So
/// it is told of nobody while nobody is picked and there is no agent 33.
#[test]
fn the_page_is_told_of_a_picked_agent_that_is_gone_and_of_33_only_if_it_is_there() {
    let mut seat = seat();
    let choice = seat.tab.lock().choice.clone();
    crate::companion::add(&mut seat.running.app);
    seat.running.app.insert_resource(choice.clone());
    let _lines = listen(&seat);
    shown(&mut seat);
    // Whom the page is told of, and whether the list has it.
    let told = |seat: &mut Seat| {
        seat.running.app.update();
        let told = seat.tab.lock().page.all().into_iter();
        let mut told = told.filter_map(|tell| match tell {
            Tell::World {
                agents, companion, ..
            } => {
                let listed = |it: &String| agents.iter().any(|agent| agent.target == *it);
                companion.map(|it| listed(&it))
            }
            _ => None,
        });
        told.next()
    };
    let until = |seat: &mut Seat, wanted: Option<bool>| {
        let began = Instant::now();
        while told(seat) != wanted {
            let waited = began.elapsed();
            assert!(waited < Duration::from_secs(20), "never {wanted:?}");
            std::thread::sleep(Duration::from_millis(5));
        }
    };
    let began = Instant::now();
    while began.elapsed() < ROUND * 2 {
        assert_eq!(told(&mut seat), None, "nobody is picked");
        std::thread::sleep(Duration::from_millis(5));
    }

    let own = |agent: &str| rig_nodes::Target {
        node: seat.node.id(),
        session: "session".to_owned(),
        agent: agent.to_owned(),
    };
    let (gone, agent_33) = (own("gone"), own("orchestrator"));
    choice.pick(gone, "gone on here".to_owned());
    until(&mut seat, Some(false));
    // Back to 33, which is not there, and then is.
    choice.pick(agent_33, "33 on here".to_owned());
    until(&mut seat, None);
    let id = rig_harness::roster::ORCHESTRATOR_ID.clone();
    rig_harness::prelude::spawn_root(seat.running.app.world_mut(), id);
    until(&mut seat, Some(true));
}

/// Lets a tab in, and gives its token.
fn enter(seat: &Seat) -> String {
    let key = need(seat.key(&seat.code().0), "no key");
    need(seat.token(&key, &seat.host()), "no token")
}

/// The first lines of the news that a tab with `token` gets.
fn first_news(seat: &Seat, token: &str) -> String {
    let host = seat.host();
    let mut stream = need(TcpStream::connect(&host).ok(), "nobody listens");
    let asked = format!(
        "GET /news HTTP/1.1\r\nhost: {host}\r\nsec-fetch-site: same-origin\r\n\
         x-rig-token: {token}\r\n\r\n"
    );
    assert!(stream.write_all(asked.as_bytes()).is_ok());
    let limit = Some(Duration::from_secs(5));
    assert!(stream.set_read_timeout(limit).is_ok());
    let (mut lines, mut all) = (BufReader::new(stream), String::new());
    while !all.contains(r#""t":"all""#) {
        let read = lines.read_line(&mut all).unwrap_or_default();
        assert!(read > 0, "the news end: {all}");
    }
    all
}

/// A machine is taken out while no tab is open. The next tab is not told of it, not
/// even once.
#[test]
fn a_new_tab_gets_nothing_of_a_machine_that_was_taken_out_before() {
    let seat = seat();
    let token = enter(&seat);
    {
        let mut inner = seat.tab.lock();
        let machine = ("gone".to_owned(), "tablet".to_owned());
        inner.page.machines(vec![machine]);
        inner.page.round();
        let agents = serde_json::from_value(json!([
            {"agent": "a", "title": "its title", "state": "idle"}
        ]));
        let agents = need(agents.ok(), "no agents");
        let session = "s".to_owned();
        for asked in inner.page.asks() {
            let agents = Vec::clone(&agents);
            let session = session.clone();
            inner
                .page
                .take(&asked, Ok(Reply::Agents { session, agents }));
        }
        let target = rig_nodes::Target {
            node: "gone".to_owned(),
            session,
            agent: "a".to_owned(),
        };
        let target = need(inner.page.key(&target).map(str::to_owned), "no agent");
        inner.act(String::new(), Action::Show { target });
        let rows = json!([{"id": "1", "kind": "agent", "text": "read of the tablet"}]);
        let rows: Vec<rig_nodes::Row> = need(serde_json::from_value(rows).ok(), "no rows");
        for asked in inner.page.asks() {
            let through = rig_nodes::Cursor {
                run: "r".to_owned(),
                at: 1,
            };
            let (turn, first, rows) = (None, 0, rows.clone());
            let all = Reply::Snapshot {
                through,
                turn,
                first,
                rows,
            };
            inner.page.take(&asked, Ok(all));
        }
        let all = format!("{:?}", inner.page.all());
        assert!(all.contains("read of the tablet"), "{all}");
    }
    let news = first_news(&seat, &token);
    assert!(!news.contains("read of the tablet"), "{news}");
}

/// One message that nobody can read is refused, and those beside it are taken. The
/// tab is told which, and keeps its place.
#[test]
fn what_cannot_be_read_holds_up_nothing_else() {
    let mut seat = seat();
    let token = enter(&seat);
    let lines = listen(&seat);
    let target = shown(&mut seat);
    drop(lines);
    let origin = format!("http://{}", seat.host());
    let headers = [("origin", origin.as_str()), ("x-rig-token", token.as_str())];
    // Half of a pair, as JavaScript writes it.
    let half = format!(
        r#"[{{"act":{{"id":"1","action":{{"t":"prompt","target":"{target}","text":"\ud83e"}}}}}}]"#
    );
    assert_eq!(
        seat.ask("POST /say", &headers, &half).0,
        400,
        "not a token that is no good"
    );
    let strange = json!([
        {"act": {"id": "2", "action": {"t": "prompt", "target": target}}},
        {"act": {"id": "3", "action": {"t": "prompt", "target": "nobody", "text": "x"}}},
        {"act": {"id": "4", "action": {"t": "draft", "target": target, "text": "kept"}}},
    ]);
    let (status, answer) = seat.own("/say", Some(&token), &strange);
    assert_eq!(status, 200);
    assert_eq!(answer.get("refused"), Some(&json!(["2", "3"])), "{answer}");
    let words = seat.tab.lock().page.words();
    assert_eq!(words.get(&target).map(|it| it.draft.as_str()), Some("kept"));
}

/// More than any queue holds is said before the agents are listed. All of it is in
/// sight.
#[test]
fn nothing_that_is_taken_is_dropped() {
    let mut seat = seat();
    let lines = listen(&seat);
    let target = shown(&mut seat);
    drop(lines);
    let mut inner = seat.tab.lock();
    inner.page = Page::default();
    let machine = (seat.node.id(), seat.node.name());
    inner.page.machines(vec![machine]);
    let show = Action::Show {
        target: target.clone(),
    };
    inner.act(String::new(), show);
    for id in 0..300 {
        let (target, text) = (target.clone(), format!("number {id}"));
        let prompt = Action::Prompt {
            target,
            text,
            queue: false,
            again: true,
        };
        inner.act(id.to_string(), prompt);
    }
    let chat = inner.page.all().pop();
    let pending = match chat {
        Some(Tell::Chat { pending, .. }) => pending.len(),
        _ => 0,
    };
    assert_eq!(pending, 300);
}

/// What the person wrote is in the file `tab`. One that cannot be read is put aside,
/// and the person is told.
#[test]
fn a_damaged_file_is_put_aside_and_told() {
    let mut seat = seat();
    let other = seat.dir.path().join("other");
    let node = seat.running.runtime.block_on(PairedNode::open(&other, "b"));
    let node = need(node.ok(), "no node");
    let text = r#"{"port":1,"words":{"k1":{"draft":"half of it"#;
    assert!(fs::write(other.join("tab"), text).is_ok());
    let runtime = seat.running.runtime.handle();
    let reach = Reach::new(node.clone(), seat.running.client(), runtime.clone());
    let tab = Tab::open(other.clone(), node, reach, runtime, Choice::default());
    seat.tab = need(tab.ok(), "no tab");
    let kept = fs::read_to_string(other.join("tab.damaged"));
    assert_eq!(kept.ok().as_deref(), Some(text));
    let token = enter(&seat);
    let news = first_news(&seat, &token);
    assert!(news.contains("tab.damaged"), "{news}");
}

/// Has the tab ask for what is new, as if a browser listened.
fn listen(seat: &Seat) -> mpsc::UnboundedReceiver<String> {
    let (send, lines) = mpsc::unbounded_channel();
    seat.tab.lock().news = Some(send);
    lines
}

/// The key of the first agent that is listed.
fn shown(seat: &mut Seat) -> String {
    let began = Instant::now();
    loop {
        seat.running.app.update();
        for tell in seat.tab.lock().page.all() {
            if let Tell::World { agents, .. } = tell
                && let Some(agent) = agents.first()
            {
                return agent.target.clone();
            }
        }
        assert!(began.elapsed() < Duration::from_secs(20), "no agent");
        std::thread::sleep(Duration::from_millis(5));
    }
}
