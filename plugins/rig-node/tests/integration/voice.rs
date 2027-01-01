//! The companion at protocol level: what the person says goes to the agent they
//! turned to, and its answer to the loudspeaker. It stands for no fox and no
//! speech, which `src/companion/tests.rs` and the real programs have.

use crate::nodes::Network;
use rig_nodes::{Reader, Row, RowKind, Target};
use rig_nodes_conformance::Speaker;

/// The person with one agent. Turning to another makes a new one, so what is not
/// played yet is never played.
pub struct Voice {
    reader: Reader,
    /// The messages whose answers were not played, oldest first.
    open: Vec<String>,
}

impl Voice {
    pub fn with(target: Target) -> Self {
        Self {
            reader: Reader::new(target),
            open: Vec::new(),
        }
    }

    pub fn target(&self) -> &Target {
        self.reader.target()
    }

    /// Has the answer to the message `id` played.
    pub fn said(&mut self, id: String) {
        self.open.push(id);
    }

    /// Reads on and plays each answer once it is whole. Whether one is still to
    /// come. One that the loudspeaker does not take waits, and nothing more comes
    /// of that by itself.
    pub fn follow(&mut self, network: &Network, from: &str, speaker: &Speaker) -> bool {
        while let Some(id) = self.open.first() {
            let asked = self.reader.next();
            let Some(reply) = network.send(from, asked.clone()) else {
                return false; // without a link only that can change it
            };
            if self.reader.take(&asked, reply).is_none() {
                self.reader = Reader::new(self.reader.target().clone());
                return true;
            }
            let Some(answer) = answer(self.reader.rows(), id, self.reader.turn().is_some()) else {
                return true;
            };
            if !answer.is_empty() && !speaker.play(&answer) {
                return false;
            }
            self.open.remove(0);
        }
        false
    }
}

/// The whole answer to the message `id`, which ends where somebody else speaks.
/// Empty if none comes, as when a restart kept the message for the next one.
fn answer(rows: &[Row], id: &str, works: bool) -> Option<String> {
    let mut rows = rows.iter();
    match rows.find(|row| row.sent.as_deref() == Some(id)) {
        Some(row) if row.kind == RowKind::Waiting => return None,
        Some(row) if row.kind == RowKind::User => {}
        _ => return Some(String::new()),
    }
    let (mut said, mut next) = (Vec::new(), false);
    for row in rows {
        match row.kind {
            RowKind::Agent => said.push(row.text.as_str()),
            RowKind::User => {
                next = true;
                break;
            }
            _ => {}
        }
    }
    (next || !works).then(|| said.join("\n"))
}
