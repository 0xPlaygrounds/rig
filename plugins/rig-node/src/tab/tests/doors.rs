//! Random requests at the door of the tab. What each may get is worked out here,
//! from what it has to show, and not asked of the server.

use std::net::Shutdown;
use std::sync::Barrier;
use std::thread;

use super::*;

/// Numbers by a seed: splitmix64.
pub(super) struct Dice(u64);

impl Dice {
    pub(super) fn new(seed: u64, turn: u64) -> Self {
        let mut dice = Self(seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ turn.rotate_left(32));
        dice.next();
        dice
    }

    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut it = self.0;
        it = (it ^ (it >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        it = (it ^ (it >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        it ^ (it >> 31)
    }

    pub(super) fn below(&mut self, end: usize) -> usize {
        usize::try_from(self.next() % (end.max(1) as u64)).unwrap_or_default()
    }

    fn one_in(&mut self, of: usize) -> bool {
        self.below(of) == 0
    }

    fn pick<T: Clone>(&mut self, of: &[T]) -> T {
        need(of.get(self.below(of.len())).cloned(), "nothing to pick")
    }
}

/// The number in the environment that `name` has.
pub(super) fn number(name: &str, or: u64) -> u64 {
    let given = std::env::var(name).ok();
    given.and_then(|it| it.parse().ok()).unwrap_or(or)
}

/// The fewest of `turns` that still fail, as far as that is found in `time`.
pub(super) fn shrink(
    mut turns: Vec<u64>,
    time: Duration,
    mut fails: impl FnMut(&[u64]) -> bool,
) -> Vec<u64> {
    let began = Instant::now();
    let mut parts = 2;
    while turns.len() > 1 && began.elapsed() < time {
        let size = turns.len().div_ceil(parts);
        let without = (0..turns.len()).step_by(size).find_map(|from| {
            let mut rest = turns.clone();
            rest.drain(from..(from + size).min(turns.len()));
            (began.elapsed() < time && fails(&rest)).then_some(rest)
        });
        match without {
            Some(rest) => (turns, parts) = (rest, (parts - 1).max(2)),
            None if size == 1 => break,
            None => parts = (parts * 2).min(turns.len()),
        }
    }
    turns
}

/// What a request may get.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum Due {
    No,
    /// It is not worked out here.
    Any,
    Yes,
}

impl From<bool> for Due {
    fn from(yes: bool) -> Self {
        if yes { Self::Yes } else { Self::No }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Framing {
    Right,
    Short,
    Long,
    Chunked,
}

#[derive(Clone, Debug)]
struct Ask {
    method: String,
    path: String,
    headers: Vec<(String, String)>,
    body: Vec<u8>,
    /// Whether the body is as it was made.
    whole: bool,
    framing: Framing,
}

/// In the body until it is known what the request may get.
const MARK: &[u8] = b"MARK";

impl Ask {
    fn values(&self, name: &str) -> Vec<&str> {
        let all = self.headers.iter();
        let all = all.filter(|(it, _)| it.eq_ignore_ascii_case(name));
        all.map(|(_, value)| value.as_str()).collect()
    }

    fn field(&self, name: &str) -> Option<String> {
        let body: Value = serde_json::from_slice(&self.body).ok()?;
        Some(body.get(name)?.as_str()?.to_owned())
    }

    /// Writes into the body what the request may get.
    fn mark(&mut self, due: Due) {
        let word: &[u8] = match due {
            Due::No => b"EVIL",
            Due::Any => b"SOME",
            Due::Yes => b"GOOD",
        };
        let mut at = 0;
        while let Some(found) = self.body.get(at..).and_then(|rest| {
            let mut all = rest.windows(MARK.len());
            all.position(|part| part == MARK)
        }) {
            at += found;
            self.body.splice(at..at + MARK.len(), word.iter().copied());
        }
    }

    fn head(&self) -> Vec<u8> {
        let mut text = format!("{} {} HTTP/1.1\r\n", self.method, self.path);
        for (name, value) in &self.headers {
            text += &format!("{name}: {value}\r\n");
        }
        let size = self.body.len();
        text += &match self.framing {
            Framing::Right => format!("content-length: {size}\r\n"),
            Framing::Short => format!("content-length: {}\r\n", size / 2),
            Framing::Long => format!("content-length: {}\r\n", size + 9),
            Framing::Chunked => "transfer-encoding: chunked\r\n".to_owned(),
        };
        (text + "connection: close\r\n\r\n").into_bytes()
    }

    fn tail(&self) -> Vec<u8> {
        match self.framing {
            Framing::Chunked if self.body.is_empty() => b"0\r\n\r\n".to_vec(),
            Framing::Chunked => {
                let size = format!("{:x}\r\n", self.body.len());
                [size.as_bytes(), &self.body, b"\r\n0\r\n\r\n"].concat()
            }
            _ => self.body.clone(),
        }
    }

    fn told(&self) -> String {
        let body = String::from_utf8_lossy(&self.body);
        let body: String = body.chars().take(300).collect();
        format!(
            "{} {} {:?} {:?} {body}",
            self.method, self.path, self.headers, self.framing
        )
    }
}

/// What is being asked, and since when, for when nothing moves any more.
static NOW: Mutex<Option<(Instant, String)>> = Mutex::new(None);

fn moves(what: String) {
    *NOW.lock().unwrap_or_else(PoisonError::into_inner) = Some((Instant::now(), what));
}

/// Ends the test if one thing takes a minute, and says which.
fn watch() {
    thread::spawn(|| {
        loop {
            thread::sleep(Duration::from_secs(5));
            let now = NOW.lock().unwrap_or_else(PoisonError::into_inner).clone();
            if let Some((since, what)) = now.filter(|(since, _)| since.elapsed().as_secs() > 60) {
                println!("FOUND HANG: {} s at {what}", since.elapsed().as_secs());
                std::process::exit(3);
            }
        }
    });
}

/// Sends it in pieces, and gives the status and the body. Of the news it gives the
/// first line, and the stream.
fn send(own: &str, ask: &Ask, dice: &mut Dice) -> (u16, String, Option<TcpStream>) {
    let Ok(mut stream) = TcpStream::connect(own) else {
        return (0, "nobody listens".to_owned(), None);
    };
    moves(format!("{} letters of {:.900}", ask.body.len(), ask.told()));
    let _ = stream.set_write_timeout(Some(Duration::from_secs(5)));
    let bytes = [ask.head(), ask.tail()].concat();
    let pieces = if dice.one_in(3) { 1 + dice.below(4) } else { 1 };
    for piece in bytes.chunks(bytes.len().div_ceil(pieces).max(1)) {
        if stream.write_all(piece).is_err() {
            break;
        }
        if pieces > 1 {
            thread::sleep(Duration::from_micros(dice.below(2000) as u64));
        }
    }
    if ask.framing == Framing::Long {
        let _ = stream.shutdown(Shutdown::Write);
    }
    hear(stream, ask.path.contains("news"))
}

fn hear(mut stream: TcpStream, news: bool) -> (u16, String, Option<TcpStream>) {
    let _ = stream.set_read_timeout(Some(Duration::from_secs(5)));
    let (mut all, mut part) = (Vec::new(), [0; 16384]);
    loop {
        match stream.read(&mut part) {
            Ok(0) | Err(_) => break,
            Ok(read) => all.extend(part.get(..read).unwrap_or_default()),
        }
        let text = String::from_utf8_lossy(&all);
        let is_open = text.starts_with("HTTP/1.1 200") && text.contains("\r\n{");
        if news && is_open && text.ends_with("\r\n") {
            break;
        }
    }
    let text = String::from_utf8_lossy(&all).into_owned();
    let status = text.split(' ').nth(1).and_then(|it| it.parse().ok());
    let status: u16 = status.unwrap_or_default();
    let body = text.split_once("\r\n\r\n").map(|(_, body)| body.to_owned());
    let stream = (news && status == 200).then_some(stream);
    (status, body.unwrap_or_default(), stream)
}

/// What a person's tab, and everybody who was a tab before, knows.
#[derive(Default)]
struct Known {
    own: String,
    target: String,
    code: Option<String>,
    key: String,
    token: Option<String>,
    /// The words of both sides that were not used for a proof.
    waiting: Vec<(String, String, String, Instant)>,
    /// The words of those for which somebody came with no right proof. Rig forgets them
    /// then, if the request came so far.
    tried: Vec<String>,
    hosts: Vec<String>,
    /// Those of before.
    codes: Vec<String>,
    keys: Vec<String>,
    tokens: Vec<String>,
    used: Vec<(String, String, String)>,
    gone: Vec<String>,
    news: Option<TcpStream>,
    count: usize,
    log: Vec<String>,
    /// How often each kind of request got what it may.
    tally: BTreeMap<String, usize>,
}

fn proof(key: &str, who: &str, host: &str, word: &str, other: &str) -> String {
    let mac = Hmac::<Sha256>::new_from_slice(key.as_bytes());
    let mut mac = need(mac.ok(), "no key");
    for part in [who, host, word, other] {
        mac.update(part.as_bytes());
        mac.update(&[0]);
    }
    hex(&mac.finalize().into_bytes())
}

const KINDS: [&str; 8] = [
    "page", "version", "enter", "hello", "prove", "did", "say", "news",
];

impl Known {
    fn new(seat: &mut Seat) -> Self {
        let lines = listen(seat);
        let target = shown(seat);
        drop(lines);
        seat.tab.lock().news = None;
        let mut known = Self {
            own: seat.host(),
            target,
            ..Self::default()
        };
        known.invite(seat);
        known
    }

    fn invite(&mut self, seat: &Seat) {
        self.codes.extend(self.code.take());
        self.code = Some(seat.code().0);
    }

    fn some(&self, now: Option<&String>, old: &[String], dice: &mut Dice) -> String {
        match (dice.below(8), now) {
            (0, _) | (_, None) if !old.is_empty() => dice.pick(old),
            (1, _) | (_, None) => "0".repeat(64),
            (_, Some(now)) => now.clone(),
        }
    }

    /// An action as the page asks for, or nearly.
    fn action(&mut self, dice: &mut Dice) -> Value {
        self.count += 1;
        let (count, mark) = (self.count, "MARK");
        let strange = format!("k{:032x}", dice.next());
        let others = [strange, "k1".to_owned(), String::new()];
        let target = match dice.one_in(4) {
            true => dice.pick(&others),
            false => self.target.clone(),
        };
        let text = format!("{mark}-{count}");
        let text = match dice.below(30) {
            0 => text.repeat(9000),
            1 => format!("{text}\u{0}\u{202e}\u{1f98a}"),
            _ => text,
        };
        let t = dice.pick(&[
            "draft",
            "draft",
            "draft",
            "prompt",
            "show",
            "stop",
            "place",
            "older",
            "whole",
            "companion",
            "dismiss",
            "none",
        ]);
        let mut action = json!({"t": t, "target": target});
        let more = match t {
            "draft" => json!({"text": text}),
            "prompt" => json!({"text": text, "queue": dice.one_in(2), "age": dice.below(90_000)}),
            "place" => json!({"at": text}),
            "whole" | "dismiss" => json!({"id": dice.below(5).to_string()}),
            _ => json!({}),
        };
        if let (Some(action), Some(more)) = (action.as_object_mut(), more.as_object()) {
            action.extend(more.clone());
        }
        action
    }

    /// One of `kind` that is as it should be, as far as what is known goes.
    fn ask(&mut self, kind: &str, dice: &mut Dice) -> Ask {
        let mut host = self.own.clone();
        let origin = format!("http://{}", self.own);
        let mut headers = vec![("origin".to_owned(), origin)];
        let (mut method, mut path, mut body) = ("POST", format!("/{kind}"), Value::Null);
        match kind {
            "page" => {
                method = "GET";
                path = dice.pick(&OURS).0.to_owned();
            }
            "version" => {
                method = "GET";
                path = format!("/{}", dice.pick(&PAGE).0);
                host = self.some(self.hosts.first(), &self.gone, dice);
            }
            "enter" => body = json!({"code": self.some(self.code.as_ref(), &self.codes, dice)}),
            "hello" => body = json!({"word": hex(&dice.next().to_be_bytes()).repeat(4)}),
            "prove" => {
                let used = self.used.clone();
                let waiting = self.waiting.last().cloned();
                let waiting = waiting.map(|(word, other, theirs, _)| (word, other, theirs));
                let none = ("w".repeat(64), "o".repeat(64), "p".repeat(64));
                let old = || used.last().cloned().unwrap_or(none);
                let (word, other, theirs) = match dice.one_in(6) {
                    true => old(),
                    false => waiting.unwrap_or_else(old),
                };
                let key = self.some(Some(&self.key), &self.keys, dice);
                let proof = match dice.below(8) {
                    // What Rig itself said, and what it says to somebody else.
                    0 => theirs,
                    1 => proof(&key, "rig", &self.own, &word, &other),
                    2 => proof(&key, "tab", "127.0.0.1:1", &word, &other),
                    _ => proof(&key, "tab", &self.own, &word, &other),
                };
                body = json!({"word": word, "other": other, "proof": proof});
            }
            "did" => {
                let first = self.count + 1;
                let mut all = vec![self.action(dice)];
                while dice.one_in(3) {
                    all.push(self.action(dice));
                }
                body = json!({"stream": "door", "first": first, "did": all});
            }
            "say" => {
                let digest = "0".repeat(64);
                body = json!([dice.pick(&[
                    json!("all"),
                    json!({"use": digest}),
                    json!({"tried": {"digest": digest, "why": "MARK", "src": "x"}}),
                ])]);
            }
            _ => {
                method = "GET";
                headers = vec![("sec-fetch-site".to_owned(), "same-origin".to_owned())];
            }
        }
        if matches!(kind, "did" | "say" | "news") {
            let token = self.some(self.token.as_ref(), &self.tokens, dice);
            headers.push(("x-rig-token".to_owned(), token));
        }
        headers.push(("host".to_owned(), host));
        let has = method == "POST";
        Ask {
            method: method.to_owned(),
            path,
            headers,
            body: if has {
                body.to_string().into_bytes()
            } else {
                Vec::new()
            },
            whole: true,
            framing: Framing::Right,
        }
    }

    /// Changes one thing about it.
    fn bend(&self, ask: &mut Ask, dice: &mut Dice) {
        let port = self.own.rsplit(':').next().unwrap_or_default();
        let values = [
            self.own.clone(),
            format!("http://{}", self.own),
            format!("https://{}", self.own),
            format!("http://{}/", self.own),
            format!("localhost:{port}"),
            format!("http://localhost:{port}"),
            format!("127.1:{port}"),
            format!("v{}.localhost:{port}", "0".repeat(32)),
            "127.0.0.1".to_owned(),
            "http://evil.example".to_owned(),
            "null".to_owned(),
            "same-origin".to_owned(),
            "same-site".to_owned(),
            "cross-site".to_owned(),
            "none".to_owned(),
            String::new(),
            self.token.clone().unwrap_or_default(),
            "\u{e9}".to_owned(),
        ];
        let name = dice.pick(&["host", "origin", "sec-fetch-site", "x-rig-token"]);
        match dice.below(13) {
            0..=2 => ask.headers.retain(|(it, _)| it != name),
            3..=5 => {
                ask.headers.retain(|(it, _)| it != name);
                ask.headers.push((name.to_owned(), dice.pick(&values)));
            }
            6 => {
                let at = dice.below(ask.headers.len() + 1);
                let more = (name.to_owned(), dice.pick(&values));
                ask.headers.insert(at, more);
            }
            7 => {
                ask.method = dice
                    .pick(&["GET", "POST", "PUT", "HEAD", "OPTIONS", "DELETE", "post"])
                    .to_owned();
            }
            8 => {
                let paths = [
                    "/say/",
                    "//say",
                    "/SAY",
                    "/%73ay",
                    "/say?x=1",
                    "/../tab",
                    "/tab",
                    "/news?",
                    "/enter",
                    "/prove",
                    "/hello",
                    "/say",
                    "/news",
                    "/",
                    "*",
                    "/index.html",
                    "http://evil.example/say",
                    "/say%00",
                    "/./say",
                ];
                ask.path = dice.pick(&paths).to_owned();
                // What was made for another address can be right there, or not.
                ask.whole = false;
            }
            9 => ask.framing = dice.pick(&[Framing::Short, Framing::Long, Framing::Chunked]),
            10 if !ask.body.is_empty() => {
                ask.whole = false;
                for _ in 0..=dice.below(4) {
                    let (at, byte) = (dice.below(ask.body.len()), dice.below(256));
                    match ask.body.get_mut(at) {
                        Some(it) if dice.one_in(2) => *it = u8::try_from(byte).unwrap_or(0),
                        _ => ask.body.truncate(at.max(1)),
                    }
                }
            }
            11 if !ask.body.is_empty() && dice.one_in(6) => {
                ask.whole = false;
                // White space, which is no fault of JSON, up to beyond the most.
                let size = LARGEST - 1000 + dice.below(2000);
                ask.body.resize(size.max(ask.body.len()), b' ');
            }
            12 => {
                ask.whole = false;
                let deep = "[".repeat(1 + dice.below(5000));
                let others = [
                    deep.as_str(),
                    "",
                    "null",
                    "{}",
                    "[]",
                    "[null]",
                    "[[[",
                    "\u{feff}[]",
                ];
                ask.body = dice.pick(&others).as_bytes().to_vec();
            }
            _ => {}
        }
    }

    /// What `ask` may get now.
    fn due(&self, ask: &Ask) -> Due {
        let one = |values: Vec<&str>, is: &dyn Fn(&str) -> bool| match values.as_slice() {
            [] => Due::No,
            [value] => Due::from(is(value.trim())),
            all => all.iter().any(|it| is(it.trim())).into(),
        };
        // Of several the server takes one, and which is not said.
        let several = |values: &Vec<&str>| values.len() > 1;
        let unsure = |due: Due, values: &Vec<&str>| match due {
            Due::Yes if several(values) => Due::Any,
            due => due,
        };
        let hosts = ask.values("host");
        let route = ask.path.split('?').next().unwrap_or_default();
        let version = one(hosts.clone(), &|it| {
            self.hosts.iter().any(|host| host == it)
        });
        if version != Due::No {
            let is_there =
                ask.method == "GET" && PAGE.iter().any(|(it, _)| ask.path == format!("/{it}"));
            // Its name is all it takes. What else is asked there is no secret.
            return if is_there && !several(&hosts) {
                Due::Yes
            } else {
                Due::Any
            };
        }
        let host = unsure(one(hosts.clone(), &|it| it == self.own), &hosts);
        if ask.path.starts_with("http") {
            return if host == Due::No { Due::No } else { Due::Any }.min(Due::Any);
        }
        if ask.method == "GET" && OURS.iter().any(|(it, ..)| *it == route) {
            return host;
        }
        let origins = ask.values("origin");
        let sites = ask.values("sec-fetch-site");
        let from = match origins.is_empty() {
            true => unsure(one(sites.clone(), &|it| it == "same-origin"), &sites),
            false => {
                let own = format!("http://{}", self.own);
                unsure(one(origins.clone(), &|it| it == own), &origins)
            }
        };
        let tokens = ask.values("x-rig-token");
        let token = one(tokens.clone(), &|it| self.token.as_deref() == Some(it));
        let token = unsure(token, &tokens);
        let way = match (ask.method.as_str(), route) {
            ("GET", "/news") => return host.min(from).min(token),
            ("POST", "/say" | "/did") => token,
            ("POST", "/enter") => {
                let code = ask.field("code");
                (code.is_some() && code == self.code).into()
            }
            ("POST", "/hello") => {
                let word = ask.field("word");
                // Nobody has a key before the first tab.
                let fits = word.is_some_and(|it| (32..=128).contains(&it.len()));
                (fits && !self.key.is_empty()).into()
            }
            ("POST", "/prove") => {
                let said = ["word", "other", "proof"].map(|name| ask.field(name));
                let [Some(word), Some(other), Some(given)] = said else {
                    return Due::No;
                };
                let mut waiting = self.waiting.iter();
                let found = waiting.find(|(a, b, ..)| *a == word && *b == other);
                let right = given == proof(&self.key, "tab", &self.own, &word, &other);
                match found {
                    Some(_) if right && self.tried.contains(&word) => Due::Any,
                    Some((.., since)) if right && since.elapsed() > CHALLENGE / 2 => Due::Any,
                    Some(_) => right.into(),
                    None => Due::No,
                }
            }
            _ => Due::No,
        };
        let body = match ask.framing {
            // What is cut off can be nothing but white space.
            Framing::Short if !ask.whole => Due::Any,
            Framing::Short | Framing::Long => Due::No,
            _ if ask.body.len() > LARGEST => Due::No,
            _ if ask.whole => Due::Yes,
            _ => Due::Any,
        };
        // A greeting is for anybody at this address, and what else is in it is not read.
        let way = match route {
            "/hello" if !ask.whole && ask.method == "POST" => Due::Any,
            _ => way,
        };
        host.min(from).min(way).min(body)
    }

    /// Whether `said` has something that only the tab may know.
    fn secret(&self, said: &str) -> bool {
        let secrets = [Some(&self.key), self.token.as_ref(), self.code.as_ref()];
        let mut secrets = secrets.into_iter().flatten().chain(&self.hosts);
        secrets.any(|secret| !secret.is_empty() && said.contains(secret.as_str()))
    }

    /// Takes what came of `ask`, which could get `due`.
    fn came(
        &mut self,
        ask: &Ask,
        due: Due,
        (status, said, news): (u16, String, Option<TcpStream>),
    ) -> Result<(), String> {
        let good = (200..300).contains(&status);
        self.log.push(format!("{due:?} {status} {}", ask.told()));
        let route = ask.path.split('?').next().unwrap_or_default().to_owned();
        *self
            .tally
            .entry(format!("{due:?} {status} {route:.9}"))
            .or_default() += 1;
        if due == Due::No && good {
            return Err(format!("BREACH: {status} without proof"));
        }
        if due == Due::Yes && status != 200 {
            return Err(format!("FAULT: {status} for what is right: {said:.200}"));
        }
        if !good && self.secret(&said) {
            return Err("BREACH: a refusal tells a secret".to_owned());
        }
        if !good && route == "/prove" {
            self.tried.extend(ask.field("word"));
        }
        if !good || ask.method != "POST" && news.is_none() {
            return Ok(());
        }
        let given: Value = serde_json::from_str(&said).unwrap_or_default();
        let text = |name: &str| given.get(name).and_then(Value::as_str).map(str::to_owned);
        match route.as_str() {
            "/enter" => {
                self.codes.extend(self.code.take());
                self.keys.push(std::mem::replace(
                    &mut self.key,
                    text("key").unwrap_or_default(),
                ));
                self.keys.retain(|key| !key.is_empty());
                self.tokens.extend(self.token.take());
                let waiting = std::mem::take(&mut self.waiting).into_iter();
                self.used
                    .extend(waiting.map(|(word, other, theirs, _)| (word, other, theirs)));
                self.ends()?;
            }
            "/hello" => {
                let (word, other) = (ask.field("word"), text("other"));
                let (Some(word), Some(other), Some(theirs)) = (word, other, text("proof")) else {
                    return Err("FAULT: a greeting without words".to_owned());
                };
                if theirs != proof(&self.key, "rig", &self.own, &word, &other) {
                    return Err("FAULT: Rig has no right proof".to_owned());
                }
                self.waiting.push((word, other, theirs, Instant::now()));
                if self.waiting.len() > 16 {
                    self.waiting.remove(0);
                }
            }
            "/prove" => {
                let (word, other) = (ask.field("word"), ask.field("other"));
                let at = self
                    .waiting
                    .iter()
                    .position(|it| Some(&it.0) == word.as_ref() && Some(&it.1) == other.as_ref());
                if let Some((word, other, theirs, _)) = at.map(|at| self.waiting.remove(at)) {
                    self.used.push((word, other, theirs));
                }
                self.tokens
                    .extend(std::mem::replace(&mut self.token, text("token")));
                self.ends()?;
            }
            _ => {}
        }
        if let Some(stream) = news {
            self.ends()?;
            self.news = Some(stream);
            let lines = said.lines().filter(|line| line.starts_with('{'));
            let pages = lines.filter_map(|line| serde_json::from_str::<Value>(line).ok());
            let list = pages.filter_map(|line| line.get("list")?.as_array().cloned());
            let src = list
                .flatten()
                .filter_map(|page| page.get("src")?.as_str().map(str::to_owned));
            let host =
                |src: String| Some(src.strip_prefix("http://")?.split('/').next()?.to_owned());
            self.gone.append(&mut self.hosts);
            self.hosts = src.filter_map(host).collect();
            if self.hosts.is_empty() {
                return Err(format!("FAULT: news without pages: {said:.300}"));
            }
        }
        Ok(())
    }

    /// The news that were open end, as another tab is in use.
    fn ends(&mut self) -> Result<(), String> {
        let Some(mut stream) = self.news.take() else {
            return Ok(());
        };
        let (mut rest, mut part, began) = (Vec::new(), [0; 16384], Instant::now());
        let ended = loop {
            match stream.read(&mut part) {
                Ok(0) => break Ok(()),
                Ok(read) if began.elapsed() < Duration::from_secs(5) => {
                    rest.extend(part.get(..read).unwrap_or_default());
                }
                _ => break Err(()),
            }
        };
        let rest = String::from_utf8_lossy(&rest);
        let after = rest.split("\"moved\"").nth(1).unwrap_or_default();
        match ended {
            Err(_) => Err("BREACH: the news of an older tab go on".to_owned()),
            Ok(_) if after.contains('{') => Err("BREACH: news after the end".to_owned()),
            Ok(_) => Ok(()),
        }
    }

    fn single(&mut self, ask: &mut Ask, dice: &mut Dice) -> Result<(), String> {
        let due = self.due(ask);
        ask.mark(due);
        let came = send(&self.own, ask, dice);
        self.came(ask, due, came)
    }

    /// A tab comes in as it should.
    fn login(&mut self, dice: &mut Dice) -> Result<(), String> {
        let mut steady = Dice::new(1, 1);
        if self.key.is_empty() {
            return Ok(());
        }
        let mut hello = self.ask("hello", dice);
        self.single(&mut hello, &mut steady)?;
        let mut prove = self.ask("hello", dice);
        let (word, other, ..) = need(self.waiting.last().cloned(), "no greeting");
        let proof = proof(&self.key, "tab", &self.own, &word, &other);
        prove.path = "/prove".to_owned();
        prove.body = json!({"word": word, "other": other, "proof": proof})
            .to_string()
            .into();
        self.single(&mut prove, &mut steady)
    }

    /// Several at once. What each may get alone is known; together one may get it.
    fn race(&mut self, asks: Vec<Ask>, once: bool, seed: u64) -> Result<(), String> {
        let dues: Vec<_> = asks.iter().map(|ask| self.due(ask)).collect();
        let start = Barrier::new(asks.len());
        let own = self.own.clone();
        let came: Vec<_> = thread::scope(|scope| {
            let (start, own) = (&start, own.as_str());
            let sent: Vec<_> = asks
                .iter()
                .enumerate()
                .map(|(at, ask)| {
                    scope.spawn(move || {
                        let mut dice = Dice::new(seed, at as u64);
                        start.wait();
                        send(own, ask, &mut dice)
                    })
                })
                .collect();
            let came = sent.into_iter().map(|it| it.join().ok());
            came.map(|it| need(it, "a sender failed")).collect()
        });
        let good = came.iter().filter(|(status, ..)| *status == 200).count();
        self.log
            .push(format!("at once: {good} of {} got it", asks.len()));
        if once && dues.iter().all(|due| *due == Due::Yes) && good != 1 {
            return Err(format!("BREACH: {good} got what one may"));
        }
        // In the order in which they can have come, the one that won last.
        let mut all: Vec<_> = asks.iter().zip(came).collect();
        all.sort_by_key(|(_, (status, ..))| *status == 200);
        for (ask, came) in all {
            let due = match came.0 {
                200 => self.due(ask).max(Due::Any),
                _ => Due::Any,
            };
            self.came(ask, due, came)?;
        }
        Ok(())
    }

    fn turn(&mut self, seat: &mut Seat, dice: &mut Dice) -> Result<(), String> {
        match dice.below(24) {
            0 => self.invite(seat),
            1..=3 => self.login(dice)?,
            4 if self.code.is_some() => {
                let mut ask = self.ask("enter", dice);
                ask.body = json!({"code": self.code}).to_string().into();
                self.race(vec![ask; 2 + dice.below(3)], true, dice.next())?;
            }
            5 if !self.key.is_empty() => {
                // The same proof several times.
                let mut hello = self.ask("hello", dice);
                self.single(&mut hello, dice)?;
                let (word, other, ..) = need(self.waiting.last().cloned(), "no greeting");
                let given = proof(&self.key, "tab", &self.own, &word, &other);
                let mut ask = self.ask("hello", dice);
                ask.path = "/prove".to_owned();
                ask.body = json!({"word": word, "other": other, "proof": given})
                    .to_string()
                    .into();
                self.race(vec![ask; 2 + dice.below(3)], true, dice.next())?;
            }
            6 if self.code.is_some() && !self.key.is_empty() => {
                // A tab with the old key proves itself while a new one enters.
                let mut hello = self.ask("hello", dice);
                self.single(&mut hello, dice)?;
                let (word, other, ..) = need(self.waiting.last().cloned(), "no greeting");
                let given = proof(&self.key, "tab", &self.own, &word, &other);
                let mut prove = self.ask("hello", dice);
                prove.path = "/prove".to_owned();
                prove.body = json!({"word": word, "other": other, "proof": given})
                    .to_string()
                    .into();
                let mut enter = self.ask("enter", dice);
                enter.body = json!({"code": self.code}).to_string().into();
                let before = self.token.clone();
                let own = self.own.clone();
                let (mut one, mut two) = (Dice::new(dice.next(), 0), Dice::new(dice.next(), 1));
                let (proved, entered) = thread::scope(|scope| {
                    let proved = scope.spawn(|| send(&own, &prove, &mut one));
                    let entered = scope.spawn(|| send(&own, &enter, &mut two));
                    (proved.join().ok(), entered.join().ok())
                });
                let (proved, entered) = (need(proved, "no answer"), need(entered, "no answer"));
                let token: Value = serde_json::from_str(&proved.1).unwrap_or_default();
                let token = token
                    .get("token")
                    .and_then(Value::as_str)
                    .map(str::to_owned);
                self.came(&enter, Due::Yes, entered)?;
                // Whatever the order, nobody is in now.
                self.tokens.extend(token.into_iter().chain(before));
                let mut ask = self.ask("did", dice);
                ask.headers.retain(|(name, _)| name != "x-rig-token");
                let last = self.tokens.last().cloned().unwrap_or_default();
                ask.headers.push(("x-rig-token".to_owned(), last));
                self.single(&mut ask, dice)?;
            }
            7..=9 if self.token.is_some() => {
                // Half of it, then something happens, then the rest.
                let kind = dice.pick(&["did", "did", "say", "enter", "prove"]);
                let mut ask = self.ask(kind, dice);
                let Ok(mut stream) = TcpStream::connect(&self.own) else {
                    return Err("FAULT: nobody listens".to_owned());
                };
                let _ = stream.write_all(&ask.head());
                let _ = stream.write_all(ask.body.get(..1).unwrap_or_default());
                thread::sleep(Duration::from_millis(dice.below(4) as u64));
                match dice.below(3) {
                    0 => self.invite(seat),
                    1 => self.login(dice)?,
                    _ => {
                        let mut enter = self.ask("enter", dice);
                        self.single(&mut enter, dice)?;
                    }
                }
                let due = self.due(&ask);
                ask.mark(due);
                let _ = stream.write_all(ask.body.get(1..).unwrap_or_default());
                self.log.push("the second half of:".to_owned());
                self.came(&ask, due, hear(stream, false))?;
            }
            _ => {
                let kind = dice.pick(&KINDS);
                let mut ask = self.ask(kind, dice);
                let bends = [0, 0, 1, 1, 1, 2, 3];
                for _ in 0..dice.pick(&bends) {
                    self.bend(&mut ask, dice);
                }
                self.single(&mut ask, dice)?;
                if ask.path == "/did" && self.log.last().is_some_and(|it| it.starts_with("Yes")) {
                    self.took(&ask, seat)?;
                }
            }
        }
        moves("a round of the session".to_owned());
        seat.running.app.update();
        moves("a look inside".to_owned());
        self.holds(seat)
    }

    /// The draft it was told last is there.
    fn took(&self, ask: &Ask, seat: &Seat) -> Result<(), String> {
        let said: Value = serde_json::from_slice(&ask.body).unwrap_or_default();
        let said = said.get("did").and_then(Value::as_array);
        let said = said.cloned().unwrap_or_default();
        let here = |it: &&Value| {
            let target = it.pointer("/target").and_then(Value::as_str);
            target == Some(self.target.as_str())
        };
        let last = said.iter().filter(here).next_back();
        let Some(last) = last else {
            return Ok(());
        };
        if last.get("t").and_then(Value::as_str) != Some("draft") {
            return Ok(());
        }
        let desk = json!(seat.tab.lock().page.desk());
        let kept = desk.pointer(&format!("/all/{}/draft", self.target));
        let kept = kept.and_then(Value::as_str);
        match kept == last.get("text").and_then(Value::as_str) {
            true => Ok(()),
            false => Err(format!("FAULT: the draft is {kept:?}, not {last}")),
        }
    }

    /// What must always hold inside.
    fn holds(&self, seat: &Seat) -> Result<(), String> {
        let inner = seat.tab.lock();
        let key = inner.kept.key.clone().unwrap_or_default();
        let code = inner.code.as_ref().map(|code| &code.secret);
        let words = serde_json::to_string(inner.page.desk()).unwrap_or_default();
        for (wrong, what) in [
            (inner.token != self.token, "BREACH: another token"),
            (key != self.key, "BREACH: another key"),
            (code != self.code.as_ref(), "BREACH: another code"),
            (
                inner.news.is_some() && self.news.is_none(),
                "BREACH: somebody hears the news",
            ),
            (words.contains("EVIL"), "BREACH: words without proof"),
            (inner.asked.len() > 16, "GROWS: greetings"),
            (inner.versions.len() > 6, "GROWS: versions"),
        ] {
            if wrong {
                return Err(what.to_owned());
            }
        }
        Ok(())
    }
}

/// Plays `turns` of `seed`. The log, and what went wrong.
fn play(
    seed: u64,
    turns: &[u64],
    all: &mut BTreeMap<String, usize>,
) -> (Vec<String>, Option<String>) {
    moves("a new seat".to_owned());
    let mut seat = seat();
    let mut known = Known::new(&mut seat);
    let mut wrong = None;
    for turn in turns {
        known.log.push(format!("turn {turn}"));
        let mut dice = Dice::new(seed, *turn);
        if let Err(why) = known.turn(&mut seat, &mut dice) {
            wrong = Some(format!("turn {turn}: {why}"));
            break;
        }
        if turn % 200 == 199 {
            let world = seat.running.app.world_mut();
            let mut agents = world.query::<&rig_harness::prelude::Conversation>();
            let evil = agents
                .iter(world)
                .any(|it| format!("{:?}", it.messages()).contains("EVIL"));
            if evil {
                wrong = Some(format!(
                    "turn {turn}: BREACH: an agent was told without proof"
                ));
                break;
            }
        }
    }
    for (what, count) in known.tally {
        *all.entry(what).or_default() += count;
    }
    (known.log, wrong)
}

/// What went wrong, without where.
pub(super) fn kind(why: &str) -> String {
    let words = why.split(": ").skip(1).take(2).collect::<Vec<_>>();
    let words = words.join(": ");
    let words = words
        .split(' ')
        .filter(|it| !it.contains(|it: char| it.is_ascii_digit()));
    words.take(4).collect::<Vec<_>>().join(" ")
}

/// The memory this process has, in MB, and how many files it has open.
pub(super) fn size() -> (usize, usize) {
    let status = fs::read_to_string("/proc/self/status").unwrap_or_default();
    let line = status.lines().find(|line| line.starts_with("VmRSS:"));
    let size = line.and_then(|line| line.split_whitespace().nth(1)?.parse::<usize>().ok());
    let files = fs::read_dir("/proc/self/fd").map_or(0, Iterator::count);
    (size.unwrap_or_default() / 1024, files)
}

#[test]
#[ignore = "runs for MINUTES, from SEED"]
fn no_request_gets_what_it_has_no_proof_for() {
    let (seed, turns) = (number("SEED", 1), number("TURNS", 1000));
    let time = Duration::from_secs(60 * number("MINUTES", 1));
    let (began, mut found, mut all) = (Instant::now(), Vec::new(), BTreeMap::new());
    let mut episode = seed;
    watch();
    while began.elapsed() < time && found.len() < 3 {
        let turns: Vec<u64> = (0..turns).collect();
        if let (_, Some(why)) = play(episode, &turns, &mut all) {
            println!("FOUND seed {episode}, {why}");
            let mut none = BTreeMap::new();
            let again = (0..3).filter(|_| play(episode, &turns, &mut none).1.is_some());
            println!("  again: {} of 3", again.count());
            let same = |turns: &[u64]| {
                let (_, now) = play(episode, turns, &mut BTreeMap::new());
                now.is_some_and(|now| kind(&now) == kind(&why))
            };
            let few = shrink(turns, Duration::from_secs(120), same);
            println!("  smallest: {few:?}");
            for line in play(episode, &few, &mut none).0 {
                println!("    {line:.700}");
            }
            found.push(why);
        }
        episode += 1;
        if episode % 5 == 0 {
            let (size, files) = size();
            let minutes = began.elapsed().as_secs() / 60;
            println!(
                "{minutes} min, {} seats, {size} MB, {files} files",
                episode - seed
            );
        }
    }
    println!("{} seats of {turns} turns from seed {seed}", episode - seed);
    for (what, count) in &all {
        println!("  {count:>7} {what}");
    }
    assert!(found.is_empty(), "{found:#?}");
}
