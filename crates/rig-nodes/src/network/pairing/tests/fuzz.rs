//! Hostile and random input at the doors of a machine: the frames of the links,
//! the pairing exchange and its code, and the files of the identity. What must
//! hold is checked from outside: nobody is let in who was not paired, no identity
//! and no pairing is replaced, nothing panics, and no secret is in an error.
//!
//! `FUZZ_SECS` and `FUZZ_SEED` say how long and from which seed. A failure prints
//! the input.

use super::super::store::Store;
use super::*;
use crate::Origin;
use iroh::SecretKey;
use std::{
    collections::BTreeMap,
    path::PathBuf,
    sync::atomic::{AtomicUsize, Ordering},
};

/// Random numbers from a seed, so that a run can be had again.
struct Dice(u64);

impl Dice {
    fn roll(&mut self, end: usize) -> usize {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        let mixed = (self.0 >> 31) ^ self.0;
        usize::try_from(mixed >> 20).unwrap_or(0) % end.max(1)
    }

    fn of<'a, T>(&mut self, all: &'a [T]) -> Option<&'a T> {
        let at = self.roll(all.len());
        all.get(at)
    }

    fn bytes(&mut self, most: usize) -> Vec<u8> {
        let count = self.roll(most + 1);
        (0..count).map(|_| self.roll(256) as u8).collect()
    }

    /// `bytes`, changed somewhere, or cut, or with something put in.
    fn change(&mut self, bytes: &mut Vec<u8>) {
        for _ in 0..=self.roll(3) {
            let at = self.roll(bytes.len() + 1);
            match self.roll(8) {
                0 => bytes.truncate(at),
                1 | 2 => {
                    let flip = 1 << self.roll(8);
                    if let Some(byte) = bytes.get_mut(at) {
                        *byte ^= flip;
                    }
                }
                3 => {
                    let more = self.bytes(12);
                    bytes.splice(at..at, more);
                }
                4 => {
                    let end = (at + self.roll(24)).min(bytes.len());
                    bytes.drain(at..end);
                }
                5 => {
                    // A part of itself again.
                    let end = (at + self.roll(64)).min(bytes.len());
                    let part = bytes.get(at..end).unwrap_or_default().to_vec();
                    bytes.splice(at..at, part);
                }
                6 => {
                    let odd: [&[u8]; 9] = [
                        b"null",
                        b"-1",
                        b"18446744073709551616",
                        b"1e999",
                        b"\\u0000",
                        b"\\ud800",
                        b"{\"",
                        b"[[[[[[[[[[[[[[[[",
                        b"\"\"",
                    ];
                    let odd = self.of(&odd).copied().unwrap_or_default();
                    bytes.splice(at..at, odd.iter().copied());
                }
                _ => bytes.extend_from_slice(b" x"),
            }
        }
    }
}

fn env(name: &str, default: u64) -> u64 {
    let given = std::env::var(name).ok();
    given.and_then(|it| it.parse().ok()).unwrap_or(default)
}

/// How many panics there were, in any task.
static PANICS: AtomicUsize = AtomicUsize::new(0);

fn count_panics() {
    let before = std::panic::take_hook();
    std::panic::set_hook(Box::new(move |why| {
        PANICS.fetch_add(1, Ordering::SeqCst);
        before(why);
    }));
}

fn hex(bytes: &[u8]) -> String {
    let all: String = bytes.iter().map(|it| format!("{it:02x}")).collect();
    match all.len() > 4_000 {
        true => format!(
            "{}... ({} bytes)",
            all.get(..4_000).unwrap_or(""),
            bytes.len()
        ),
        false => all,
    }
}

/// What the session got, each with the machine it was from.
type Got = Arc<Mutex<Vec<(String, Request)>>>;

fn serve_and_note(node: &PairedNode, lookup: &MemoryLookup, got: &Got) -> JoinHandle<()> {
    lookup.add_endpoint_info(node.node.address());
    let (node, got) = (node.clone(), got.clone());
    tokio::spawn(async move {
        node.serve(move |pending| {
            let got = got.clone();
            async move {
                match pending.accept() {
                    Ok(taken) => {
                        got.lock()
                            .unwrap_or_else(PoisonError::into_inner)
                            .push(taken);
                        accepted()
                    }
                    Err(why) => Reply::Rejected(why),
                }
            }
        })
        .await;
    })
}

fn a_request(dice: &mut Dice, own: &Target, id: usize) -> Request {
    let other = |text: &str| text.to_owned();
    let mut target = own.clone();
    match dice.roll(12) {
        0 => target.node = other("somebody"),
        1 => target.session = other("another"),
        2 => target.agent = other("unknown"),
        3 => {
            target = Target {
                node: other(""),
                session: other(""),
                agent: other(""),
            }
        }
        _ => {}
    }
    let at = || Cursor {
        run: "run".into(),
        at: id as u64,
    };
    let op = match dice.roll(7) {
        0 => Op::Read { after: None },
        1 => Op::Read { after: Some(at()) },
        2 => Op::List,
        3 => Op::Older {
            at: at(),
            before: id,
        },
        4 => Op::Whole {
            at: at(),
            row: "r".into(),
            from: 1,
        },
        5 => Op::Cancel {
            id: format!("c{id}"),
            turn: 1,
        },
        _ => Op::Submit {
            id: format!("s{id}"),
            text: format!("words {id}"),
            from: Origin::Person,
            queue: id.is_multiple_of(2),
        },
    };
    Request { target, op }
}

/// Sends `bytes` as a request on `conn`. What came back, if anything.
async fn send(conn: &Connection, bytes: &[u8], finish: bool) -> Option<Vec<u8>> {
    let (mut send, mut recv) = conn.open_bi().await.ok()?;
    send.write_all(bytes).await.ok()?;
    match finish {
        true => send.finish().ok()?,
        false => send.reset(3u32.into()).ok()?,
    }
    recv.read_to_end(1 << 20).await.ok()
}

async fn greet(conn: &Connection, word: &[u8]) -> Option<Vec<u8>> {
    timeout(Duration::from_secs(2), send(conn, word, true))
        .await
        .ok()?
}

/// Two machines that are paired, a stranger, and what they say to the first.
#[tokio::test(flavor = "multi_thread")]
#[ignore = "it takes FUZZ_SECS"]
async fn fuzz_the_frames() -> Result<()> {
    count_panics();
    let temp = tempfile::tempdir()?;
    let lookup = MemoryLookup::new();
    let a = PairedNode::bind(&temp.path().join("a"), Some("a"), loopback(&lookup)?).await?;
    let b = PairedNode::bind(&temp.path().join("b"), Some("b"), loopback(&lookup)?).await?;
    let c = PairedNode::bind(&temp.path().join("c"), Some("c"), loopback(&lookup)?).await?;
    let got = Got::default();
    let _serving = (
        serve_and_note(&a, &lookup, &got),
        serve(&b, &lookup),
        serve(&c, &lookup),
    );
    let (code, check) = a.invite()?;
    confirm(&a, &b, &code, check, true).await?;
    let own = read(&a).target;
    a.publish(own.clone())?;
    let pairing = a.peers().into_iter().next().context("not paired")?.0;
    let (peers, id) = (a.peers(), a.id());
    let to = a.node.endpoint.id();
    let (began, limit) = (Instant::now(), Duration::from_secs(env("FUZZ_SECS", 20)));
    let mut dice = Dice(env("FUZZ_SEED", 1_000_001));
    let (mut frames, mut let_in, mut strangers, mut whole) = (0_usize, 0_usize, 0, 0);
    let mut round = 0;
    while began.elapsed() < limit {
        round += 1;
        // The stranger has an identity, and says that it is paired.
        let stranger = dice.roll(4) == 0;
        let from = if stranger { &c } else { &b };
        let alpn: &[u8] = match dice.roll(12) {
            0 => super::super::super::ALPN,
            1 => PAIR,
            _ => PAIRED,
        };
        let conn = timeout(Duration::from_secs(3), from.node.endpoint.connect(to, alpn)).await;
        let Ok(Ok(conn)) = conn else { continue };
        let mut word = b"open".to_vec();
        if dice.roll(6) == 0 {
            dice.change(&mut word);
        }
        let ready = greet(&conn, &word).await;
        let ready = ready.as_deref() == Some(b"ready");
        ensure!(
            !ready || (!stranger && word == b"open" && alpn == PAIRED),
            "FAULT let in: stranger {stranger}, alpn {}, greeting {}",
            hex(alpn),
            hex(&word)
        );
        for _ in 0..40 {
            frames += 1;
            let request = a_request(&mut dice, &own, frames);
            let mut bytes = serde_json::to_vec(&request)?;
            match dice.roll(10) {
                0 | 1 => whole += 1,
                2 => bytes = dice.bytes(300),
                3 => {
                    let size = [MAX - 1, MAX, MAX + 1, MAX * 3][dice.roll(4)];
                    bytes.resize(size.max(bytes.len()), b' ');
                }
                4 => {
                    let deep = dice.roll(20_000);
                    bytes = [vec![b'['; deep], bytes].concat();
                }
                _ => dice.change(&mut bytes),
            }
            let finish = dice.roll(12) != 0;
            let answer = timeout(Duration::from_secs(4), send(&conn, &bytes, finish)).await;
            let taken = std::mem::take(&mut *got.lock().unwrap_or_else(PoisonError::into_inner));
            let sent: Option<Request> = serde_json::from_slice(&bytes).ok();
            let fits = finish && bytes.len() <= MAX;
            for (peer, request) in &taken {
                let right = ready
                    && *peer == pairing
                    && fits
                    && sent.as_ref() == Some(request)
                    && (request.target == own
                        || request.op == Op::List && request.target.node == own.node);
                ensure!(
                    right,
                    "FAULT taken from {peer}: {request:?}, sent {}",
                    hex(&bytes)
                );
            }
            ensure!(taken.len() < 2, "FAULT taken twice: {}", hex(&bytes));
            let_in += taken.len();
            strangers += usize::from(stranger);
            let Ok(answer) = answer else {
                anyhow::bail!("FAULT no answer and no end in 4 s: {}", hex(&bytes));
            };
            if let Some(answer) = answer.filter(|it| !it.is_empty()) {
                let reply: Result<Reply, _> = serde_json::from_slice(&answer);
                ensure!(reply.is_ok(), "FAULT the answer is none: {}", hex(&answer));
            }
            if conn.close_reason().is_some() {
                break;
            }
        }
        conn.close(0u32.into(), b"");
        ensure!(
            PANICS.load(Ordering::SeqCst) == 0,
            "FAULT a panic in round {round}"
        );
        ensure!(
            a.peers() == peers && a.id() == id,
            "FAULT the pairings changed"
        );
        if round % 20 == 0 {
            // It still serves who is paired.
            let link = linked(&b, "a").await?;
            let fine = link.request(read(&a)).await?;
            ensure!(fine == accepted(), "FAULT it serves nobody: {fine:?}");
            got.lock().unwrap_or_else(PoisonError::into_inner).clear();
        }
    }
    println!(
        "FUZZ frames: {round} links, {frames} frames, {strangers} of a stranger, {whole} unchanged, {let_in} taken"
    );
    ensure!(let_in > 0 && strangers > 0, "it reached nothing");
    Ok(())
}

const MAX: usize = crate::MAX_REQUEST;

/// What a hostile machine may say at each turn of a pairing. Whether it was told that
/// it is paired, and the first bytes that it sent, where the secret of the code goes.
async fn attack(
    dice: &mut Dice,
    from: &PairedNode,
    to: EndpointId,
    secret: &[u8],
) -> (bool, Vec<u8>) {
    let mut sent = Vec::new();
    let attempt = async {
        let conn = from.node.endpoint.connect(to, PAIR).await.ok()?;
        let names: [&[u8]; 9] = [
            b"c",
            b"a",
            b"old",
            b"",
            b"!used",
            b"../x",
            b"\xff\xfe",
            b"c\nd",
            &[b'n'; 300],
        ];
        let name = match dice.roll(3) {
            0 => dice.of(&names).copied().unwrap_or_default(),
            _ => b"c",
        };
        let mut hello = [secret, name].concat();
        if dice.roll(3) == 0 {
            dice.change(&mut hello);
        }
        sent = hello.get(..16).unwrap_or_default().to_vec();
        let alias = send(&conn, &hello, true).await?;
        if dice.roll(12) == 0 {
            return None;
        }
        let mut done = false;
        for word in [&b"ready"[..], b"saved", b"paired"] {
            let mut word = word.to_vec();
            match dice.roll(14) {
                0 => dice.change(&mut word),
                1 => word = b"paired".to_vec(),
                2 => continue,
                _ => {}
            }
            let answer = send(&conn, &word, true).await?;
            // Said once it is saved as paired. An empty answer is only a stream that ended,
            // as of one who is refused.
            done |= answer == b"paired";
        }
        Some(done)
    };
    let attempt = timeout(Duration::from_secs(3), attempt).await;
    (attempt.ok().flatten().unwrap_or(false), sent)
}

/// An invitation that strangers try to use, and codes that are none.
#[tokio::test(flavor = "multi_thread")]
#[ignore = "it takes FUZZ_SECS"]
async fn fuzz_the_pairing() -> Result<()> {
    count_panics();
    let temp = tempfile::tempdir()?;
    let lookup = MemoryLookup::new();
    let a = PairedNode::bind(&temp.path().join("a"), Some("a"), loopback(&lookup)?).await?;
    let old = PairedNode::bind(&temp.path().join("old"), Some("old"), loopback(&lookup)?).await?;
    let mut strangers = Vec::new();
    for at in 0..4 {
        let dir = temp.path().join(format!("c{at}"));
        strangers.push(PairedNode::bind(&dir, Some("c"), loopback(&lookup)?).await?);
    }
    let _serving = (serve(&a, &lookup), serve(&old, &lookup));
    for it in &strangers {
        lookup.add_endpoint_info(it.node.address());
    }
    let (code, check) = a.invite()?;
    confirm(&a, &old, &code, check, true).await?;
    let pin = a.peers().into_iter().next().context("not paired")?;
    let (id, to) = (a.id(), a.node.endpoint.id());
    let (began, limit) = (Instant::now(), Duration::from_secs(env("FUZZ_SECS", 20)));
    let mut dice = Dice(env("FUZZ_SEED", 2_000_001));
    let (mut tries, mut paired, mut declined, mut codes) = (0, 0, 0, 0);
    let (mut lucky, mut lates, mut before) = (0, 0, (false, false, 0));
    let mut shown = began;
    while began.elapsed() < limit {
        // What the round before let in only now had its yes, and is none of this one.
        let late = a.peers();
        ensure!(
            late.len() == 1 || before == (true, true, 1),
            "FAULT let in late: {late:?}, the round before had a yes, the code, asked: {before:?}"
        );
        for (_, name) in late.iter().filter(|it| **it != pin) {
            lates += 1;
            a.unpair(name)?;
        }
        // 1. Somebody is invited, and others try as well.
        let (code, check) = a.invite()?;
        let raw = BASE64.decode(code.as_bytes())?;
        let (_, secret) = raw.split_at_checked(32).context("no secret")?;
        let yes = dice.roll(3) != 0;
        let asked = Arc::new(AtomicUsize::new(0));
        let inviter = {
            let asked = asked.clone();
            tokio::spawn(async move {
                let Ok(Ok(check)) = timeout(Duration::from_secs(8), check).await else {
                    return;
                };
                asked.fetch_add(1, Ordering::SeqCst);
                let _ = timeout(Duration::from_secs(5), check.confirm(yes)).await;
            })
        };
        let mut told = 0;
        let mut knew = false;
        for _ in 0..1 + dice.roll(4) {
            tries += 1;
            let from = dice.of(&strangers).context("nobody")?;
            // Most have the code, and the others one close to it.
            let mut secret = secret.to_vec();
            let guesses = dice.roll(3) == 0;
            if guesses {
                let at = dice.roll(16);
                if let Some(byte) = secret.get_mut(at) {
                    *byte ^= 1 << dice.roll(8);
                }
            }
            let (is_told, sent) = attack(&mut dice, from, to, &secret).await;
            // A changed guess can be right again.
            let right = sent == raw.get(32..48).unwrap_or_default();
            lucky += usize::from(guesses && right);
            knew |= right;
            told += usize::from(is_told);
        }
        inviter.abort();
        let _ = inviter.await;
        if shown.elapsed() > Duration::from_secs(60) {
            shown = Instant::now();
            println!(
                "SO FAR {tries} attempts, {paired} let in, {lucky} guesses changed to the code, {lates} let in late"
            );
        }
        let now = a.peers();
        ensure!(
            now.contains(&pin),
            "FAULT who was paired is not any more: {now:?}"
        );
        ensure!(a.id() == id, "FAULT another identity");
        let new = now.len() - 1;
        let asked = asked.load(Ordering::SeqCst);
        ensure!(
            new <= 1 && told <= 1,
            "FAULT one code let {new} in, {told} were told so"
        );
        ensure!(asked <= 1, "FAULT one code asked {asked} times");
        before = (yes, knew, asked);
        ensure!(
            new == 0 || before == (true, true, 1),
            "FAULT let in without a yes or the code, {lucky} lucky and {lates} late so far: {now:?}, a yes, the code, asked: {before:?}, \
             told {told}, try {tries}"
        );
        (paired, declined) = (paired + new, declined + usize::from(asked == 1 && !yes));
        let names: Vec<_> = a.pairing.lock().store.peers.keys().cloned().collect();
        for name in names.iter().filter(|name| *name != "old") {
            a.unpair(name)?;
        }
        ensure!(PANICS.load(Ordering::SeqCst) == 0, "FAULT a panic");

        // 2. Codes that are none, and what is said of them.
        for _ in 0..30 {
            codes += 1;
            let mut given = code.as_bytes().to_vec();
            match dice.roll(5) {
                0 => given = dice.bytes(90),
                1 => given = BASE64.encode(dice.bytes(48)).into_bytes(),
                // One of this machine itself.
                2 => {
                    given = {
                        let id = old.node.endpoint.id();
                        BASE64
                            .encode([id.as_bytes().as_slice(), secret].concat())
                            .into()
                    }
                }
                _ => dice.change(&mut given),
            }
            let given = String::from_utf8_lossy(&given).into_owned();
            if given.len() == 64 && *given != **code {
                // It may be for a machine that is nowhere. That one is not waited for.
                let parsed = BASE64
                    .decode(&given)
                    .ok()
                    .and_then(|it| EndpointId::from_bytes(it.get(..32)?.try_into().ok()?).ok());
                if parsed.is_some_and(|it| it != old.node.endpoint.id()) {
                    continue;
                }
            }
            if *given == **code {
                continue;
            }
            let before = old.peers();
            let why = timeout(Duration::from_secs(4), old.pair(&given, ignore)).await;
            let Ok(Err(why)) = why else {
                anyhow::bail!("FAULT a code that is none was taken or hangs: {given:?}");
            };
            let why = format!("{why:?} {why:#}");
            let leaks = given.len() > 7 && why.contains(&given) || why.contains(code.as_str());
            ensure!(!leaks, "FAULT the code is in the error: {why}");
            ensure!(old.peers() == before, "FAULT the pairings changed");
        }
    }
    println!(
        "FUZZ pairing: {tries} attempts, {paired} let in with a yes, {declined} with a no, {codes} codes, \
         {lucky} guesses changed to the code, {lates} let in late"
    );
    ensure!(paired > 0 && declined > 0, "it reached nothing");
    Ok(())
}

/// What is in the folder of an identity: each name with what is there.
type Files = BTreeMap<String, Vec<u8>>;

fn files(dir: &Path) -> Files {
    let all = fs::read_dir(dir).into_iter().flatten().flatten();
    let all = all.filter_map(|it| {
        let name = it.file_name().into_string().ok()?;
        let kind = it.file_type().ok()?;
        let what = match kind.is_file() {
            true => fs::read(it.path()).ok()?,
            false => format!("{kind:?}").into_bytes(),
        };
        Some((name, what))
    });
    all.collect()
}

fn put(dir: &Path, files: &Files) -> Result<()> {
    let _ = fs::remove_dir_all(dir);
    fs::create_dir(dir)?;
    fs::set_permissions(dir, fs::Permissions::from_mode(0o700))?;
    for (name, bytes) in files {
        fs::write(dir.join(name), bytes)?;
        fs::set_permissions(dir.join(name), fs::Permissions::from_mode(0o600))?;
    }
    Ok(())
}

/// One identity as it was at several moments of its life, and who was let in then.
struct Life {
    id: EndpointId,
    moments: Vec<Files>,
    /// Every pairing that was ever complete.
    paired: Vec<(String, EndpointId, String)>,
}

fn life(dir: &Path) -> Result<Life> {
    let (mut store, key) = Store::open(dir, Some("self"))?;
    let (own, mut moments, mut paired) = (dir.join(SELF), Vec::new(), Vec::new());
    moments.push(files(&own));
    for (name, complete) in [("x", true), ("y", false), ("z", true)] {
        store.enroll(name.to_owned(), SecretKey::generate().public(), complete)?;
        moments.push(files(&own));
        let pins = store.peers.iter().filter(|(_, pin)| pin.complete);
        paired.extend(pins.map(|(name, pin)| (name.clone(), pin.id, pin.pairing.clone())));
    }
    store.remove("x")?;
    moments.push(files(&own));
    Ok(Life {
        id: key.public(),
        moments,
        paired,
    })
}

/// Identities that were cut short, changed, or mixed from two moments or two
/// machines.
#[test]
#[ignore = "it takes FUZZ_SECS"]
fn fuzz_the_files() -> Result<()> {
    let temp = tempfile::tempdir()?;
    let lives = [
        life(&temp.path().join("one"))?,
        life(&temp.path().join("two"))?,
    ];
    let dir = temp.path().join("node");
    fs::create_dir(&dir)?;
    fs::set_permissions(&dir, fs::Permissions::from_mode(0o700))?;
    let own: PathBuf = dir.join(SELF);
    let (began, limit) = (Instant::now(), Duration::from_secs(env("FUZZ_SECS", 20)));
    let mut dice = Dice(env("FUZZ_SEED", 3_000_001));
    let (mut tries, mut opened, mut refused) = (0_usize, 0_usize, 0_usize);
    // What is no breach and is to be known: see the log.
    let (mut odd, mut revived, mut differ) = (0_usize, 0_usize, 0_usize);
    let mut shown = BTreeMap::<&str, usize>::new();
    while began.elapsed() < limit {
        for _ in 0..50 {
            tries += 1;
            let first = dice.of(&lives).context("no life")?;
            let mut now = dice.of(&first.moments).context("no moment")?.clone();
            let mut what = Vec::new();
            let mut plain = true;
            for _ in 0..=dice.roll(2) {
                let name = ["key", "identity", "peers"][dice.roll(3)];
                match dice.roll(8) {
                    0 | 1 => {
                        // Of another moment, or of another machine.
                        let other = dice.of(&lives).context("no life")?;
                        let other = dice.of(&other.moments).context("no moment")?;
                        if let Some(bytes) = other.get(name) {
                            now.insert(name.to_owned(), bytes.clone());
                        }
                        what.push(format!("{name} of another moment"));
                    }
                    2 | 3 => {
                        let bytes = now.entry(name.to_owned()).or_default();
                        let to = dice.roll(bytes.len() + 1);
                        bytes.truncate(to);
                        what.push(format!("{name} cut to {to}"));
                    }
                    4 | 5 => {
                        plain = false;
                        dice.change(now.entry(name.to_owned()).or_default());
                        what.push(format!("{name} changed"));
                    }
                    6 => {
                        now.remove(name);
                        what.push(format!("no {name}"));
                    }
                    _ => what.push("as it was".to_owned()),
                }
            }
            put(&own, &now)?;
            let kind = dice.roll(30);
            let at = own.join(["key", "identity", "peers"][dice.roll(3)]);
            match kind {
                0 => fs::set_permissions(&at, fs::Permissions::from_mode(0o644)).unwrap_or(()),
                1 => {
                    let _ = fs::remove_file(&at);
                    let _ = std::os::unix::fs::symlink("/etc/hostname", &at);
                }
                2 => {
                    let _ = fs::remove_file(&at);
                    let _ = fs::create_dir(&at);
                }
                3 => fs::set_permissions(&own, fs::Permissions::from_mode(0o755))?,
                _ => {}
            }
            let before = files(&own);
            let known = PairedNode::known(&dir);
            let open = Store::open(&dir, Some("a-new-name"));
            let input = || {
                let all = before
                    .iter()
                    .map(|(name, bytes)| format!("{name} {}", hex(bytes)));
                format!(
                    "{what:?}, kind {kind}: {}",
                    all.collect::<Vec<_>>().join("; ")
                )
            };
            ensure!(files(&own) == before, "FAULT it was changed: {}", input());
            ensure!(
                !dir.join("self.new").exists(),
                "FAULT a new one was begun: {}",
                input()
            );
            match open {
                Ok((store, key)) => {
                    opened += 1;
                    let life = lives.iter().find(|it| it.id == key.public());
                    let Some(life) = life else {
                        anyhow::bail!("FAULT a new identity: {}", input());
                    };
                    let pins = store.active().map(|pin| (pin.id, pin.pairing.clone()));
                    let pins: Vec<_> = pins.collect();
                    let was = |(id, pairing): &(EndpointId, String)| {
                        let mut all = lives.iter().flat_map(|it| &it.paired);
                        all.any(|(_, it, name)| it == id && name == pairing)
                    };
                    let all_were = pins.iter().all(was);
                    ensure!(
                        all_were || !plain,
                        "FAULT let in who never was: {}",
                        input()
                    );
                    if !all_were {
                        // A letter of an id or of a pairing is another one, and nothing
                        // notices.
                        odd += 1;
                        *shown.entry("odd").or_default() += 1;
                        if shown.get("odd") == Some(&1) {
                            println!("ODD a changed pin is taken: {}", input());
                        }
                    }
                    let last = life.moments.last().and_then(|it| it.get("peers"));
                    revived +=
                        usize::from(all_were && !pins.is_empty() && before.get("peers") != last);
                    let own_id = key.public().to_string();
                    let wanted: HashSet<_> =
                        pins.into_iter().map(|(_, it)| it).chain([own_id]).collect();
                    let known = known?.context("FAULT it is not known")?;
                    let known: HashSet<_> = known.into_iter().collect();
                    ensure!(
                        known == wanted,
                        "FAULT known {known:?}, let in {wanted:?}: {}",
                        input()
                    );
                }
                Err(why) => {
                    refused += 1;
                    let why = format!("{why:?} {why:#}");
                    let key = before.get("key").filter(|it| it.len() >= 8);
                    let leaks = key.is_some_and(|key| why.contains(&hex(key)));
                    ensure!(!leaks, "FAULT the key is in the error: {why}");
                    if let Ok(Some(known)) = known {
                        differ += 1;
                        *shown.entry("differ").or_default() += 1;
                        if shown.get("differ") <= Some(&3) {
                            println!(
                                "DIFFER refused ({why}), and known is {known:?}: {}",
                                input()
                            );
                        }
                    }
                }
            }
            let _ = fs::set_permissions(&own, fs::Permissions::from_mode(0o700));
        }
    }
    println!(
        "FUZZ files: {tries} identities, {opened} opened, {refused} refused. {odd} with a changed pin, \
         {revived} with the peers of an earlier moment, {differ} refused and yet known"
    );
    ensure!(opened > 0 && refused > 0, "it reached nothing");
    Ok(())
}
