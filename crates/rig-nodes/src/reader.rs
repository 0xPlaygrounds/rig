//! What a reader keeps of one conversation, and how a reply changes it.

use crate::{Cursor, Op, Reply, Request, Row, Target};

#[cfg(test)]
mod tests;

/// The newest rows of one conversation as a window shows them. Use a new one
/// for each target a window turns to.
///
/// A reply counts only if its request is the one the reader would send now. So
/// one that comes late, from an old link, or for another target changes
/// nothing.
///
/// ```
/// use rig_nodes::{Cursor, Reader, Reply, Target};
///
/// let text = String::from;
/// let target = Target { node: text("n"), session: text("s"), agent: text("a") };
/// let mut reader = Reader::new(target);
/// let asked = reader.next();
/// let through = Cursor { run: text("r"), at: 7 };
/// let all = Reply::Snapshot { through, turn: None, first: 0, rows: Vec::new() };
/// assert!(reader.take(&asked, all.clone()));
/// assert!(!reader.take(&asked, all), "it is late now");
/// ```
#[derive(Clone, Debug)]
pub struct Reader {
    target: Target,
    at: Option<Cursor>,
    turn: Option<u64>,
    first: usize,
    rows: Vec<Row>,
}

impl Reader {
    pub fn new(target: Target) -> Self {
        Self {
            target,
            at: None,
            turn: None,
            first: 0,
            rows: Vec::new(),
        }
    }

    fn asks(&self, op: Op) -> Request {
        let target = self.target.clone();
        Request { target, op }
    }

    /// What to ask for what is new.
    pub fn next(&self) -> Request {
        let after = self.at.clone();
        self.asks(Op::Read { after })
    }

    /// What to ask for older rows. `None` when it has them all.
    pub fn older(&self) -> Option<Request> {
        let at = self.at.clone()?;
        let before = self.first;
        (before > 0).then(|| self.asks(Op::Older { at, before }))
    }

    /// Takes the reply to `asked`. `false` leaves all as it was.
    pub fn take(&mut self, asked: &Request, reply: Reply) -> bool {
        match reply {
            Reply::Older { first, mut rows } if self.older().as_ref() == Some(asked) => {
                let fits = !rows.is_empty() && first + rows.len() == self.first;
                if fits {
                    rows.append(&mut self.rows);
                    (self.first, self.rows) = (first, rows);
                }
                fits
            }
            Reply::Snapshot {
                through,
                turn,
                first,
                rows,
            } if *asked == self.next() => {
                (self.at, self.turn) = (Some(through), turn);
                (self.first, self.rows) = (first, rows);
                true
            }
            Reply::Delta {
                through,
                turn,
                at,
                rows,
            } if *asked == self.next() => {
                let have = self.at.as_ref();
                let on = have.is_some_and(|have| have.run == through.run && have.at <= through.at);
                if !on || at > self.first + self.rows.len() {
                    return false;
                }
                // It can begin above what this reader has.
                self.rows.truncate(at.saturating_sub(self.first));
                self.rows.extend(rows);
                self.first = self.first.min(at);
                (self.at, self.turn) = (Some(through), turn);
                true
            }
            _ => false,
        }
    }

    pub fn target(&self) -> &Target {
        &self.target
    }

    /// Where it stands, for [`Op::Whole`]. `None` before its first reply.
    pub fn at(&self) -> Option<&Cursor> {
        self.at.as_ref()
    }

    /// How many older rows it does not have.
    pub fn first(&self) -> usize {
        self.first
    }

    pub fn rows(&self) -> &[Row] {
        &self.rows
    }

    /// The turn that runs, to stop it.
    pub fn turn(&self) -> Option<u64> {
        self.turn
    }
}
