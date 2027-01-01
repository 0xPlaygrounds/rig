//! What a reader keeps of one conversation, and how a reply changes it.

use crate::{Op, Reply, Row};

#[cfg(test)]
mod tests;

/// The rows of one conversation as a window shows them. It reads on with
/// [`next`](Self::next) and [`take`](Self::take), in a new one for each target
/// it turns to.
///
/// ```
/// use rig_nodes::{Reader, Reply};
///
/// let mut reader = Reader::default();
/// let all = Reply::Snapshot { through: 7, turn: None, rows: Vec::new() };
/// assert!(reader.take(all));
/// assert_eq!(reader.through(), Some(7));
/// ```
#[derive(Clone, Debug, Default)]
pub struct Reader {
    through: Option<u64>,
    turn: Option<u64>,
    rows: Vec<Row>,
}

impl Reader {
    /// What to ask next.
    pub fn next(&self) -> Op {
        Op::Read {
            after: self.through,
        }
    }

    /// Takes the reply to a read. `false` leaves all as it was: for a reply
    /// that came too late, one that is for a reader elsewhere, and any other.
    pub fn take(&mut self, reply: Reply) -> bool {
        match reply {
            Reply::Snapshot {
                through,
                turn,
                rows,
            } if self.through.is_none_or(|have| have <= through) => {
                *self = Self {
                    through: Some(through),
                    turn,
                    rows,
                };
                true
            }
            Reply::Delta {
                after,
                through,
                turn,
                at,
                rows,
            } if self.through == Some(after) && at <= self.rows.len() => {
                self.through = Some(through);
                self.turn = turn;
                self.rows.truncate(at);
                self.rows.extend(rows);
                true
            }
            _ => false,
        }
    }

    pub fn rows(&self) -> &[Row] {
        &self.rows
    }

    /// The turn that runs, to stop it.
    pub fn turn(&self) -> Option<u64> {
        self.turn
    }

    pub fn through(&self) -> Option<u64> {
        self.through
    }
}
