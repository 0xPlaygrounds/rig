//! Hostile and random input at the control socket. Whoever can reach it is the
//! person, as it is in their private folder. So what must hold is that nothing
//! ends the Rig, that only a whole and exact request changes who is paired, and
//! that a secret which was given is not said again.

use std::io::{ErrorKind, Read, Write};
use std::net::Shutdown;
use std::os::unix::net::UnixStream;
use std::path::Path;
use std::sync::atomic::AtomicUsize as Count;

use super::*;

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
}

fn env(name: &str, default: u64) -> u64 {
    let given = std::env::var(name).ok();
    given.and_then(|it| it.parse().ok()).unwrap_or(default)
}

static PANICS: Count = Count::new(0);

fn frame(kind: u8, size: u32, text: &[u8]) -> Vec<u8> {
    [&[kind][..], &size.to_be_bytes(), text].concat()
}

/// The messages in `bytes`, as far as they are whole.
fn heard(mut bytes: &[u8]) -> Vec<(u8, String)> {
    let mut all = Vec::new();
    while let Some((head, rest)) = bytes.split_at_checked(5) {
        let [kind, a, b, c, d] = *head else { break };
        let size = u32::from_be_bytes([a, b, c, d]) as usize;
        let Some((text, rest)) = rest.split_at_checked(size) else {
            break;
        };
        all.push((kind, String::from_utf8_lossy(text).into_owned()));
        bytes = rest;
    }
    all
}

/// An identity in `dir` that is paired with a machine called `laptop`.
fn paired(seat: &Seat, dir: &Path) -> PairedNode {
    let runtime = &seat.running.runtime;
    let open = |name: &str| {
        let node = runtime.block_on(PairedNode::open(&dir.join(name), name));
        need(node.ok(), "no node")
    };
    let (own, laptop) = (open("own"), open("other").id());
    runtime.block_on(own.close());
    drop(own);
    let pin = serde_json::json!([["laptop", {
        "id": laptop, "pairing": "p1", "added": "2027-01-01", "complete": true,
    }]]);
    let saved = fs::write(dir.join("own/self/peers"), pin.to_string());
    assert!(saved.is_ok(), "{saved:?}");
    let node = open("own");
    assert_eq!(node.peers(), [("p1".to_owned(), "laptop".to_owned())]);
    node
}

#[test]
#[ignore = "it takes FUZZ_SECS"]
fn fuzz_the_socket() {
    let before = std::panic::take_hook();
    std::panic::set_hook(Box::new(move |why| {
        PANICS.fetch_add(1, Ordering::SeqCst);
        before(why);
    }));
    let seat = seat();
    let home = Home::at(seat.dir.path());
    let node = paired(&seat, seat.dir.path());
    let desk = Desk {
        node: node.clone(),
        ..desk(&seat, Some("start-7"))
    };
    assert!(desk.open(&home).is_ok());
    let (peers, id) = (node.peers(), node.id());
    let (began, limit) = (
        std::time::Instant::now(),
        Duration::from_secs(env("FUZZ_SECS", 20)),
    );
    let mut dice = Dice(env("FUZZ_SEED", 4_000_001));
    let (mut tries, mut answered, mut echoed, mut resets) = (0_usize, 0_usize, 0_usize, 0_usize);
    let secret = "Q7hVb2xkaGVyZXNhc2VjcmV0dGhhdG5vYm9keXNob3VsZHNlZWFnYWluAAAAAAAA";
    while began.elapsed() < limit {
        tries += 1;
        let words = [
            "status",
            "held",
            "open",
            "unpair nobody",
            "unpair l",
            "unpair lapto",
            "unpair LAPTOP",
            "unpair laptop ",
            "unpair laptop x",
            "unpair ",
            "unpair",
            "pair",
            "working",
            "",
            "status ",
            " status",
            "STATUS",
            "status\n",
            "open built-in x",
            "held held",
        ];
        let mut text = words
            .get(dice.roll(words.len()))
            .copied()
            .unwrap_or_default()
            .as_bytes()
            .to_vec();
        let with_secret = dice.roll(8) == 0;
        if with_secret {
            text = format!("pair {secret}").into_bytes();
        }
        for _ in 0..dice.roll(3) {
            let at = dice.roll(text.len() + 1);
            match dice.roll(3) {
                0 => text.insert(at, dice.roll(256) as u8),
                1 if at < text.len() => text[at] ^= 1 << dice.roll(8),
                _ => text.truncate(at),
            }
        }
        // That one is right.
        if text == b"unpair laptop" {
            continue;
        }
        let size = match dice.roll(10) {
            0 => u32::MAX,
            1 => 64 * 1024 + 1,
            2 => text.len() as u32 + 1 + dice.roll(9) as u32,
            3 => 0,
            _ => text.len() as u32,
        };
        let kind = match dice.roll(6) {
            0 => dice.roll(256) as u8,
            _ => Kind::Ask as u8,
        };
        let mut bytes = frame(kind, size, &text);
        if dice.roll(10) == 0 {
            bytes = (0..dice.roll(400)).map(|_| dice.roll(256) as u8).collect();
        }
        // An answer to what `pair` asks for, which is no code.
        let given = format!("{secret}{}", dice.roll(1_000));
        if text == b"pair" {
            let answer = [Kind::Answer as u8, Kind::Say as u8][dice.roll(2)];
            bytes.extend(frame(answer, given.len() as u32, given.as_bytes()));
        }
        let Ok(mut stream) = UnixStream::connect(home.node_socket()) else {
            panic!("FAULT nobody listens after {tries}");
        };
        let _ = stream.set_read_timeout(Some(Duration::from_secs(20)));
        let _ = stream.write_all(&bytes);
        if dice.roll(12) == 0 {
            continue;
        }
        let _ = stream.shutdown(Shutdown::Write);
        let mut said = Vec::new();
        let read = stream.read_to_end(&mut said);
        // It hangs up on what it does not understand, also if there is more to read.
        let cut = matches!(&read, Err(why) if why.kind() == ErrorKind::ConnectionReset);
        resets += usize::from(cut);
        assert!(read.is_ok() || cut, "FAULT no end: {read:?} for {bytes:?}");
        let said = heard(&said);
        answered += usize::from(!said.is_empty());
        let all: Vec<_> = said.iter().map(|(_, text)| text.as_str()).collect();
        if all.iter().any(|text| text.contains(&secret[..48])) {
            echoed += 1;
            if echoed == 1 {
                println!("FAULT the code is said again: {all:?}");
            }
        }
        assert_eq!(node.peers(), peers, "FAULT the pairings changed");
        assert_eq!(node.id(), id, "FAULT another identity");
        assert_eq!(PANICS.load(Ordering::SeqCst), 0, "FAULT a panic");
        if tries % 50 == 0 {
            assert_eq!(said_by(&home, "status"), Kind::Done);
        }
    }
    println!(
        "FUZZ socket: {tries} connections, {answered} answered, {resets} cut off, {echoed} said a code again"
    );
    assert!(answered > 0, "it reached nothing");
    assert_eq!(echoed, 0, "FAULT a code is in an error");
}

fn said_by(home: &Home, request: &str) -> Kind {
    super::said(home, request).0
}
