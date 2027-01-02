use std::io::{BufRead, BufReader, Read, Write};
use std::net::TcpStream;
use std::process::{Command, Stdio};

use rig_harness_test_support::MemoryStore;

use super::*;
mod desktop;
mod session;
use session::Running;
fn need<T>(value: Option<T>, what: &str) -> T {
    assert!(value.is_some(), "{what}");
    value.unwrap_or_else(|| std::process::abort())
}
fn calling() -> rig_harness::rig_core::Model<
    rig_harness::rig_core::test_utils::MockScript,
    rig_harness::rig_core::test_utils::MockRuntime,
> {
    use rig_harness_test_support::{calls, reply};
    rig_harness::rig_core::Model::from_stream_turns([
        calls("same", "act", json!({"how":"work"})),
        reply("finished"),
    ])
}

mod hands;

/// A session, and the tab of its machine. Nothing of it is the user's own.
struct Seat {
    store: MemoryStore,
    node: PairedNode,
    running: Running,
    tab: Tab,
    dir: tempfile::TempDir,
}

fn seat() -> Seat {
    let dir = need(tempfile::tempdir().ok(), "no directory");
    let store = MemoryStore::default();
    let home = dir.path().join("node");
    let (running, node) = Running::start(&store, &calling(), &home);
    let reach = running.route(&node, &home);
    let tab = Tab::open(home, node.clone(), reach, running.runtime.handle());
    let tab = need(tab.ok(), "no tab");
    Seat {
        store,
        node,
        running,
        tab,
        dir,
    }
}

/// What the page asks for is written out in its files, and somebody answers each of it. A
/// view that was joined without its other half shows here.
#[test]
fn every_question_of_the_page_has_an_answer() {
    let mut asked = std::collections::BTreeSet::new();
    for (file, text) in PAGE.iter().filter(|(name, _)| name.ends_with(".js")) {
        for (at, line) in text.lines().enumerate() {
            let code = line.trim_start();
            if code.starts_with("//") || code.starts_with('*') || code.starts_with("/*") {
                continue;
            }
            let place = format!("{file}:{}: {code}", at + 1);
            assert!(
                !code.contains("{ op,") && !code.contains(", op }"),
                "write the name out: {place}"
            );
            for rest in code.split("op: ").skip(1) {
                let name = rest
                    .strip_prefix('\'')
                    .and_then(|rest| rest.split('\'').next());
                assert!(name.is_some(), "write the name out: {place}");
                asked.extend(name.map(|name| (name.to_owned(), place.clone())));
            }
        }
    }
    assert!(asked.len() > 15, "{asked:?}");
    let missing: Vec<_> = (asked.iter())
        .filter(|(name, _)| !super::super::daemon::is_answered(name))
        .collect();
    assert!(missing.is_empty(), "nobody answers: {missing:#?}");
    assert!(!super::super::daemon::is_answered("unheard_of"));
}

/// A file that was joined and that nothing loads is a view that nobody sees.
#[test]
fn every_file_of_the_page_and_the_tab_is_used() {
    let page: Vec<(&str, &str)> = PAGE.to_vec();
    let tab = OURS.iter();
    let tab: Vec<(&str, &str)> = tab
        .map(|(path, _, text)| (path.trim_start_matches('/'), *text))
        .collect();
    for files in [page, tab] {
        for (name, _) in files
            .iter()
            .filter(|(name, _)| !matches!(*name, "" | "index.html"))
        {
            let mut others = files.iter().filter(|(other, _)| other != name);
            let used = others.any(|(_, text)| {
                text.contains(&format!("'./{name}'")) || text.contains(&format!("\"{name}\""))
            });
            assert!(used, "nothing loads {name}");
        }
    }
}

/// A build from before refuses a row with more than it knows, and hangs up on a question
/// that it does not know. Then its sessions would be in no list.
#[test]
fn what_a_build_does_not_know_is_neither_told_nor_asked() {
    for knows in [true, false] {
        let dir = need(tempfile::tempdir().ok(), "no directory");
        let home = dir.path().join("node");
        let (mut running, node) = Running::start(&MemoryStore::default(), &calling(), &home);
        let desk = running.route_as(&node, &home, knows);
        let began = std::time::Instant::now();
        while running.listed(&desk, Op::Sessions).is_empty() {
            assert!(began.elapsed() < Duration::from_secs(10), "no session");
        }
        assert_eq!(running.listed(&desk, Op::ListAbout), [knows]);
        let response = running.runtime.block_on(desk.invoke(
            None,
            "one".into(),
            "test".into(),
            json!({"op":"settings"}),
        ));
        let refused = need(response.ok(), "no reply");
        assert_eq!(refused.pointer("/error/why"), Some(&json!("refused")));
        let target = rig_nodes::Target {
            node: "local".into(),
            session: "session".into(),
            agent: running.agent.clone(),
        };
        let response = running.runtime.block_on(desk.invoke(
            Some((target, "first".into())),
            "two".into(),
            "test".into(),
            json!({"op":"commands"}),
        ));
        let refused = need(response.ok(), "no command reply");
        assert_eq!(refused.pointer("/error/why"), Some(&json!("refused")));
        assert_eq!(running.listed(&desk, Op::Sessions), [false]);
        assert_eq!(running.listed(&desk, Op::ListAbout), [knows]);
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
        let mut bytes = Vec::new();
        let _ = stream.read_to_end(&mut bytes);
        let answer = String::from_utf8_lossy(&bytes);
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
    let target = format!("k{}", "0".repeat(32));
    {
        let mut inner = seat.tab.lock();
        let text = "half".to_owned();
        inner.page.act(
            Action::Draft {
                target,
                text,
                at: None,
            },
            String::new(),
        );
        assert!(inner.keep());
    }
    let runtime = seat.running.runtime.handle();
    let other = need(tempfile::tempdir().ok(), "no directory");
    let other = other.path().join("node");
    let node = seat.running.runtime.block_on(PairedNode::open(&other, "b"));
    let node = need(node.ok(), "no node");
    assert!(fs::copy(home.join("tab"), other.join("tab")).is_ok());
    let reach = seat.running.route(&node, &other);
    let tab = need(Tab::open(other, node, reach, runtime).ok(), "no tab");
    let mut inner = tab.lock();
    assert_ne!(inner.kept.port, port, "it is taken by the first");
    assert_eq!(drafts(&mut inner), ["half"]);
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
    assert!(fs::create_dir(&DirBuilder::new(), &folder).is_ok());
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
        assert!(fs::create_dir(&DirBuilder::new(), &folder).is_ok());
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

/// The tab is told that something was taken only once the disk has it. It says it
/// again until then, and it is done once.
#[test]
fn what_the_disk_does_not_have_was_not_taken() {
    let mut seat = seat();
    let token = enter(&seat);
    let lines = listen(&seat);
    let target = shown(&mut seat);
    drop(lines);
    let nowhere = seat.dir.path().join("nowhere");
    let home = std::mem::replace(&mut seat.tab.lock().home, nowhere);
    let did = json!({"stream": "s", "first": 1, "did": [
        {"t": "prompt", "target": target, "text": "hello"},
    ]});
    let says = |token: &str| seat.own("/did", Some(token), &did);
    assert_eq!((says(&token).0, says(&token).0), (507, 507));
    seat.tab.lock().home = home;
    assert_eq!(says(&token), (200, json!({"taken": 1})));
    let kept = fs::read_to_string(seat.dir.path().join("node/tab"));
    assert_eq!(kept.unwrap_or_default().matches("hello").count(), 1);
    // A newer tab takes the place of this one.
    enter(&seat);
    assert_eq!(says(&token).0, 403);
}

/// A machine that is paired with none, started again after nobody said that it
/// ends. The tab finds the same agents, with what was typed for them.
#[test]
fn a_machine_that_was_never_paired_is_the_same_after_a_restart() {
    let mut seat = seat();
    // An agent that nobody spoke with is not saved.
    seat.running.speak();
    let home = seat.dir.path().join("node");
    let _lines = listen(&seat);
    let target = shown(&mut seat);
    let draft = Action::Draft {
        target: target.clone(),
        text: "half a thought".to_owned(),
        at: None,
    };
    seat.tab.lock().page.act(draft, String::new());
    seat.tab.keep();
    let id = seat.node.id();
    let Seat {
        store,
        node,
        running,
        tab,
        dir: _dir,
    } = seat;
    drop((running, tab, node));

    let (running, again) = Running::start(&store, &calling(), &home);
    let runtime = running.runtime.handle().clone();
    assert_eq!((again.id(), again.name()), (id, "test".to_owned()));
    // Whom the person had picked is saved by the machine's id, so the page
    // still marks the same agent.
    let picked = rig_nodes::Target {
        node: again.id(),
        session: "session".to_owned(),
        agent: running.agent.clone(),
    };
    let reach = running.route(&again, &home);
    let tab = Tab::open(home, again, reach, &runtime);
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
    assert_eq!(drafts(&mut tab.lock()), ["half a thought"]);
}

/// A lost pick never silently falls back to another agent.
#[test]
fn pick_survives_a_missing_target() {
    let mut seat = seat();
    let _lines = listen(&seat);
    shown(&mut seat);
    let choice = seat.tab.lock().choice.clone();
    let gone = rig_nodes::Target {
        node: seat.node.id(),
        session: "gone".into(),
        agent: "gone".into(),
    };
    choice.pick(gone.clone(), "gone".into());
    let mut page = Page::default();
    choice.tell_page(&mut page);
    assert!(page.all().iter().any(
        |tell| matches!(tell, Tell::World{companion: Some(it),..} if *it == Page::key_of(&gone))
    ));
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
        inner.page.act(Action::Show { target }, String::new());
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

/// A newer tab ends the news of the one before, with a word of why and nothing after
/// it.
#[test]
fn a_takeover_ends_the_news_of_the_older_tab() {
    let seat = seat();
    let mut lines = listen(&seat);
    let mut inner = seat.tab.lock();
    inner.moved();
    inner.say("next".to_owned());
    drop(inner);
    assert!(lines.try_recv().is_ok_and(|line| line.contains("moved")));
    let after = lines.try_recv();
    assert_eq!(after, Err(mpsc::error::TryRecvError::Disconnected));
}

/// What nobody can read holds up nothing that comes with it or after it.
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
    let half = r#"{"stream":"s","first":1,"did":[{"t":"draft","target":"k","text":"\ud83e"}]}"#;
    let (status, _) = seat.ask("POST /did", &headers, half);
    assert_eq!(status, 400, "it is no fault of the token");
    let strange = json!({"stream": "s", "first": 2, "did": [
        {"t": "prompt", "target": target},
        {"t": "prompt", "target": "nobody", "text": "x"},
        {"t": "draft", "target": target, "text": "kept"},
    ]});
    let answer = seat.own("/did", Some(&token), &strange);
    assert_eq!(answer, (200, json!({"taken": 4})));
    assert_eq!(drafts(&mut seat.tab.lock()), ["kept"]);
}

/// What is in the boxes of a page that is new.
fn drafts(inner: &mut Inner) -> Vec<String> {
    let all = inner.page.all().into_iter().find_map(|tell| match tell {
        Tell::Drafts { drafts, .. } => Some(drafts),
        _ => None,
    });
    all.unwrap_or_default().into_values().collect()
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
    let reach = seat.running.route(&node, &other);
    let tab = Tab::open(other.clone(), node, reach, runtime);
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

#[test]
fn a_continuation_is_refused_before_it_can_disconnect_an_older_owner() {
    let mut seat = seat();
    let _news = listen(&seat);
    let key = shown(&mut seat);
    let (target, incarnation) = need(seat.tab.lock().page.listing(&key), "no session");
    let router = seat.tab.lock().choice.clone();
    let op = Op::Submit {
        id: "b".into(),
        attached: Vec::new(),
        continues: Some("a".into()),
        text: "rest".into(),
        from: rig_nodes::Origin::Person,
        queue: false,
    };
    for op in [
        op.clone(),
        Op::Attached {
            incarnation,
            op: Box::new(op),
        },
    ] {
        let request = rig_nodes::Request {
            target: target.clone(),
            op,
        };
        let answer = seat.running.runtime.block_on(router.ask(request));
        assert_eq!(answer, Ok(Reply::Rejected(Reject::Invalid)));
    }
    assert_eq!(shown(&mut seat), key);
}

#[test]
fn closing_from_an_earlier_listing_cannot_reach_the_replacement_owner() {
    let mut seat = seat();
    let token = enter(&seat);
    let _news = listen(&seat);
    let key = shown(&mut seat);
    let (target, run) = need(seat.tab.lock().page.listing(&key), "no session");
    assert_eq!(run, "first");
    // The daemon has the current owner. The last listing the tab saw still names the earlier one.
    let mut page = Page::default();
    page.machines(vec![(target.node.clone(), "here".into())]);
    let asked = need(page.asks().pop(), "no list request");
    let row = need(
        serde_json::from_value(json!({
            "id":target.session, "incarnation":"previous", "start":"previous", "pid":1,
            "agents":[{"agent":target.agent,"title":"agent","state":"idle"}]
        }))
        .ok(),
        "no row",
    );
    page.take(&asked, Ok(Reply::Sessions(vec![row])));
    assert_eq!(page.listing(&key), Some((target, "previous".into())));
    {
        let mut inner = seat.tab.lock();
        inner.news = None;
        inner.page = page;
    }
    let close = |id: &str| {
        json!({
            "target":key, "id":id, "page":"test",
            "request":{"op":"session", "action":"close"}
        })
    };
    let (status, answer) = seat.own("/call", Some(&token), &close("close"));
    assert_eq!(status, 200);
    assert_eq!(
        answer,
        json!({"ok":{"failed":"The session restarted. Choose the agent again."}})
    );
    // The tab did not get that, and asks again. The session is gone from the list by now.
    seat.tab.lock().page = Page::default();
    let again = seat.own("/call", Some(&token), &close("close"));
    assert_eq!(again, (200, answer));
    let (_, gone) = seat.own("/call", Some(&token), &close("another"));
    assert_eq!(gone.pointer("/error/why"), Some(&json!("gone")));
}
