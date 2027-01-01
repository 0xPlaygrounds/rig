"""Plants one fault in the product, by its name in reverify-e-47.md. Never for the product."""
import sys

PAIRING = "crates/rig-nodes/src/network/pairing.rs"
STORE = "crates/rig-nodes/src/network/pairing/store.rs"
NETWORK = "crates/rig-nodes/src/network.rs"
HOST = "plugins/rig-node/src/host.rs"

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
}

for path, old, new in PLANTS[sys.argv[1]]:
    with open(path) as file:
        text = file.read()
    assert text.count(old) == 1, (path, text.count(old), old)
    with open(path, "w") as file:
        file.write(text.replace(old, new))
