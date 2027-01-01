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
    "P2": [(VOICE, "    pub(crate) finishing: bool,\n    /// 33's model call", "    pub(crate) finishing: bool,\n    forgot: usize,\n    /// 33's model call"),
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
                        Companion::default()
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
    "P4": [(SENDING, 'Err(Lost::Unsent) => return unsent("the machine is not reachable"),',
            "Err(Lost::Unsent) => return None,")],
    # The answer of the agent before is spoken after another was picked.
    "P5": [(SENDING, "        if !companion.has_begun(words) {\n            under.left.store(true, Ordering::SeqCst);\n        }",
            "        let _ = (&companion, words, under);"),
           (VOICE, "if !pipeline.is_open() || !pipeline.picked.has_begun(words) {",
            "if !pipeline.is_open() {")],
    # A line goes to whoever is picked as it is sent.
    "P6": [(FACE, "        let to = std::mem::take(&mut self.to);\n",
            "        self.to = Companion::default();\n        let to = self.picked.clone();\n")],
    # The fox names who is picked, and not whom the recording is for.
    "P7": [("plugins/rig-voice/src/plugin.rs", "let recording = pipeline.hears.clone();",
            "let recording = pipeline.hears.as_ref().map(|_| pipeline.picked.clone());")],
    # The same of a line.
    "P8": [(FACE, "            (true, _) => &self.to,\n", "            (true, _) => &self.picked,\n")],
    # Who is picked is forgotten in a restart.
    "P9": [("crates/rig-harness/src/companion.rs", "#[reflect(Resource, Saved, Default)]\n", "#[reflect(Resource, Default)]\n")],
    # What a removed machine had waiting is not dropped.
    "P10": [("plugins/rig-node/src/lib.rs", "unasked.forget(|peer| removed.iter().any(|Removed(removed, _)| removed == peer));",
             "unasked.forget(|_| false);")],
    # Words that were not sent are not kept.
    "P11": [(SENDING, "    let kept = file.filter(|file| {\n", "    let kept = file.filter(|_| false).filter(|file| {\n")],
    # A question of 33 is shown beside a line for another agent.
    "P12": [(FACE, "let asks = asks.filter(|_| to.is_none()).map(|(_, asks)| asks);",
             "let asks = asks.filter(|_| self.picked.is_33()).map(|(_, asks)| asks);")],
    # An empty recording is not told.
    "P13": [(VOICE, 'world.write_message(Notice::info(agent, "Voice: heard nothing."));', "let _ = agent;")],
    # A picked agent that cannot be reached is let go of, and 33 is picked.
    "P14": [(SENDING, "    mut companion: ResMut<Companion>,\n) {\n    let Some(node) = node else { return };\n",
             """    mut companion: ResMut<Companion>,
    reach: Option<Res<Reach>>,
) {
    let Some(node) = node else { return };
    let gone = reach.zip(companion.partner()).is_some_and(|(reach, partner)| {
        partner.node != reach.own && (reach.link_to)(&partner.node).is_none()
    });
    if gone {
        companion.pick(None);
    }
""")],
}

# The product before a change of partner was counted and took effect in one place.
OLD = "d445bbf9f766b34cca88fb4b597b1e29960e49dd"
TRIAL = "plugins/rig-voice/src/plugin/tests/trial.rs"
if sys.argv[1] == "OLD":
    import subprocess
    door = "#[cfg(feature = \"trial\")]\npub mod trial;\n"
    for path, add in [("crates/rig-harness/src/companion.rs", ""), (HOST, ""), (SENDING, door), (FACE, door),
                      (VOICE, ""), ("plugins/rig-voice/src/plugin.rs", ""),
                      ("plugins/rig-voice/src/plugin/tests/pipeline.rs", "")]:
        old = subprocess.run(["git", "show", f"{OLD}:{path}"], check=True, capture_output=True, text=True).stdout
        with open(path, "w") as file:
            file.write(old + add)
    PLANTS["OLD"] = [
        (TRIAL, "&pipeline.picked);\n    if pipeline.is_wanted(&wanted) && !piped",
         "world.resource::<Companion>());\n    let _ = pipeline;\n    if wanted.open && !piped"),
        (TRIAL, "companion.partner().map(|it| it.name.clone())", "companion.0.as_ref().map(|it| it.name.clone())"),
        ("plugins/rig-node/src/companion/trial.rs", "    super::add(app);\n",
         """    super::add(app);
    app.add_command(
        "talk-to-33",
        "back to 33",
        |_: In<NoArgs>, mut companion: ResMut<Companion>| companion.0 = None,
    );
"""),
    ]

for path, old, new in PLANTS[sys.argv[1]]:
    with open(path) as file:
        text = file.read()
    assert text.count(old) == 1, (path, text.count(old), old)
    with open(path, "w") as file:
        file.write(text.replace(old, new))
