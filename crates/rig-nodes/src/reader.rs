//! What a reader keeps of one conversation, and how a reply changes it.

use crate::{Cursor, Op, Reply, Request, Row, Target};

#[cfg(test)]
mod tests;

/// What a reply changed in a [`Reader`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Change {
    /// No row. The turn can have begun or ended.
    Nothing,
    /// Its rows are others now.
    All,
    /// The rows from this place on, counted from the first it has.
    From(usize),
    /// This many came above those it had.
    Above(usize),
}

/// The newest rows of one conversation as a window shows them. Use a new one
/// for each target a window turns to.
///
/// A reply counts only if its request is the one the reader would send now. So
/// one that comes late, from an old link, or for another target changes
/// nothing.
///
/// ```
/// use rig_nodes::{Change, Cursor, Reader, Reply, Target};
///
/// let text = String::from;
/// let target = Target { node: text("n"), session: text("s"), agent: text("a") };
/// let mut reader = Reader::new(target);
/// let asked = reader.next();
/// let through = Cursor { run: text("r"), at: 7 };
/// let all = Reply::Snapshot { through, turn: None, first: 0, rows: Vec::new() };
/// assert_eq!(reader.take(&asked, all.clone()), Some(Change::All));
/// assert_eq!(reader.take(&asked, all), None, "it is late now");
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

    /// Takes the reply to `asked`, and says what it changed. `None` leaves all
    /// as it was, as for a reply whose places are no numbers of rows.
    pub fn take(&mut self, asked: &Request, reply: Reply) -> Option<Change> {
        match reply {
            Reply::Older { first, mut rows } if self.older().as_ref() == Some(asked) => {
                let above = rows.len();
                if above == 0 || first.checked_add(above) != Some(self.first) {
                    return None;
                }
                rows.append(&mut self.rows);
                (self.first, self.rows) = (first, rows);
                Some(Change::Above(above))
            }
            Reply::Snapshot {
                through,
                turn,
                first,
                rows,
            } if *asked == self.next() => {
                first.checked_add(rows.len())?;
                (self.at, self.turn) = (Some(through), turn);
                (self.first, self.rows) = (first, rows);
                Some(Change::All)
            }
            Reply::Delta {
                through,
                turn,
                at,
                rows,
            } if *asked == self.next() => {
                let have = self.at.as_ref();
                let on = have.is_some_and(|have| have.run == through.run && have.at <= through.at);
                at.checked_add(rows.len())?;
                // Fits, as each reply that was taken did.
                let end = self.first.saturating_add(self.rows.len());
                if !on || at > end {
                    return None;
                }
                let change = match at.checked_sub(self.first) {
                    Some(from) if from == self.rows.len() && rows.is_empty() => Change::Nothing,
                    Some(from) => Change::From(from),
                    // It begins above what this reader has.
                    None => Change::All,
                };
                self.rows.truncate(at.saturating_sub(self.first));
                self.rows.extend(rows);
                self.first = self.first.min(at);
                (self.at, self.turn) = (Some(through), turn);
                Some(change)
            }
            _ => None,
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
