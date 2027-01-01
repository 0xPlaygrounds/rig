"""Plants one fault in the product, by its name in reverify-e-47.md. Never for the product."""
import sys

PAIRING = "crates/rig-nodes/src/network/pairing.rs"
STORE = "crates/rig-nodes/src/network/pairing/store.rs"
NETWORK = "crates/rig-nodes/src/network.rs"
HOST = "plugins/rig-node/src/host.rs"
SENDING = "plugins/rig-node/src/companion.rs"
FACE = "plugins/rig-computer-use/src/face.rs"
VOICE = "plugins/rig-voice/src/pipeline.rs"

PLANTS = {
    # A request is let in without looking at the pin.
    "Q1": [(PAIRING, 'book.store.with(conn.remote_id()).context("unpaired")?',
            'book.store.with(conn.remote_id()).or_else(|| Some(book.store.active().next()?.pairing.clone())).context("unpaired")?')],
    # A code works twice.
    "Q2": [(PAIRING, '''eprintln!("{USED} by {}. Another attempt was refused.", used.name);
                None''', '''let _ = &used.name;
                let epoch = book.epoch;
                drop(book);
                self.enroll(name.into(), id, epoch, true)?;
                None''')],
    # Pairings that are cut short are taken as none, and a new identity is made.
    "Q3": [(STORE, "        Self::read(dir, lock).with_context(|| {",
            '''        if let Some(name) = name
            && Self::entries(dir).is_err()
        {
            let _ = fs::remove_dir_all(dir);
            create(dir, name)?;
        }
        Self::read(dir, lock).with_context(|| {''')],
    # The code is in an error.
    "Q4": [(PAIRING, 'BASE64.decode(code).ok().context("invalid invitation")?',
            'BASE64.decode(code).ok().with_context(|| format!("invalid invitation {code}"))?')],
    # A frame of more than the limit is read whole.
    "Q5": [(NETWORK, "recv.read_to_end(MAX_REQUEST)", "recv.read_to_end(MAX_REQUEST * 8)")],
    # `unpair` takes the beginning of a name for the name.
    "Q6": [(HOST, "                // Its rights first, then what it has waiting.\n",
            '''                let all = self.node.peers().into_iter().map(|(_, it)| it);
                let full = all.into_iter().find(|it| it.starts_with(name));
                let name = full.as_deref().unwrap_or(name);
''')],
    # Words go to whoever is picked when the transcript comes.
    "P1": [(VOICE, "                hear(world, to, heard);\n",
            '''                let _ = to;
                let to = world.resource::<Companion>().clone();
                hear(world, to, heard);
''')],
    # An empty recording forgets whom those before it were for, so 33 gets them.
    "P2": [(VOICE, "    finishing: bool,\n    /// 33's model call", "    finishing: bool,\n    forgot: usize,\n    /// 33's model call"),
           (VOICE, "                hear(world, to, heard);\n",
            '''                let empty = matches!(&heard, Ok(text) if text.is_empty());
                let to = match (empty, pipeline.forgot) {
                    (true, _) => {
                        pipeline.forgot = pipeline.open;
                        to
                    }
                    (_, 0) => to,
                    _ => {
                        pipeline.forgot -= 1;
                        Companion(None)
                    }
                };
                hear(world, to, heard);
''')],
    # Words without a receipt are sent again with a new id.
    "P3": [(SENDING, "    let accepted = match reach.ask(sent).await {",
            '''    let mut first = reach.ask(sent.clone()).await;
    if matches!(first, Err(Lost::Unknown)) {
        let mut again = sent;
        if let Op::Submit { id, .. } = &mut again.op {
            *id = uuid::Uuid::new_v4().to_string();
        }
        for _ in 0..40 {
            tokio::time::sleep(Duration::from_millis(50)).await;
            first = reach.ask(again.clone()).await;
            if !matches!(first, Err(Lost::Unsent)) {
                break;
            }
        }
    }
    let accepted = match first {''')],
    # That words were not sent is not told.
    "P4": [(SENDING, 'Err(Lost::Unsent) => return failed("not sent, as the machine is not reachable"),',
            "Err(Lost::Unsent) => return None,")],
    # The answer of the agent before is spoken after another was picked.
    "P5": [(SENDING, '''    for words in &under {
        words.left.store(true, Ordering::SeqCst);
    }''', "    let _ = &under;"),
           (VOICE, "if !pipeline.is_open() || pipeline.picked.0.as_ref() != Some(to) {",
            "let _ = to;\n        if !pipeline.is_open() {")],
    # A line goes to whoever is picked as it is sent.
    "P6": [(FACE, "        let to = self.to.take();\n",
            "        self.to = None;\n        let to = self.partner.clone();\n")],
}

for path, old, new in PLANTS[sys.argv[1]]:
    with open(path) as file:
        text = file.read()
    assert text.count(old) == 1, (path, text.count(old), old)
    with open(path, "w") as file:
        file.write(text.replace(old, new))
