//! What the session's shell counts in and owes: an instant since the
//! session began, a count of frames or polls, a count of bytes, and an
//! obligation. Each number has only the operations that cannot wrap or
//! panic, so a deadline cannot be added to a byte count and the shell's
//! modules deny raw arithmetic.

use std::time::Duration;

/// A time since the session began.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug, Default)]
pub(crate) struct At(Duration);

impl At {
    pub(crate) const fn of(since_start: Duration) -> Self {
        Self(since_start)
    }

    pub(crate) const fn get(self) -> Duration {
        self.0
    }

    /// The instant `span` later; `None` when a `Duration` cannot hold it.
    pub(crate) fn after(self, span: Duration) -> Option<Self> {
        self.0.checked_add(span).map(Self)
    }

    /// How long ago `earlier` was; zero when it is not earlier.
    pub(crate) fn since(self, earlier: Self) -> Duration {
        self.0.saturating_sub(earlier.0)
    }
}

/// A number of frames, inputs or lanes. It stops at its ends.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug, Default)]
pub(crate) struct Count(usize);

impl Count {
    pub(crate) const ZERO: Self = Self(0);
    pub(crate) const ONE: Self = Self(1);

    pub(crate) const fn of(count: usize) -> Self {
        Self(count)
    }

    pub(crate) const fn get(self) -> usize {
        self.0
    }

    pub(crate) const fn is_zero(self) -> bool {
        self.0 == 0
    }

    pub(crate) const fn plus(self, more: Self) -> Self {
        Self(self.0.saturating_add(more.0))
    }

    pub(crate) const fn less(self, fewer: Self) -> Self {
        Self(self.0.saturating_sub(fewer.0))
    }
}

/// A number of bytes, by [`Protocol::size`](crate::link::Protocol::size). It stops at its ends.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug, Default)]
pub(crate) struct Bytes(usize);

impl Bytes {
    pub(crate) const ZERO: Self = Self(0);

    pub(crate) const fn of(bytes: usize) -> Self {
        Self(bytes)
    }

    pub(crate) const fn get(self) -> usize {
        self.0
    }

    pub(crate) const fn plus(self, more: Self) -> Self {
        Self(self.0.saturating_add(more.0))
    }

    pub(crate) const fn less(self, fewer: Self) -> Self {
        Self(self.0.saturating_sub(fewer.0))
    }

    /// Whether `more` bytes fit under `cap` beside these.
    pub(crate) const fn fits(self, more: Self, cap: usize) -> bool {
        more.0 <= cap.saturating_sub(self.0)
    }

    /// As part of a total that is reported.
    pub(crate) const fn total(self) -> u64 {
        self.0 as u64
    }
}

/// Add `by` to a total that is reported. It stops at `u64::MAX`.
pub(crate) fn tally(total: &mut u64, by: u64) {
    *total = total.saturating_add(by);
}

/// Something the session owes its peer: a frame on its way to the edge, a
/// close status that was asked for. It ends in one of three ways, each by
/// value, and a test build counts one that was dropped instead.
#[must_use = "an obligation ends as taken, refused or abandoned"]
#[derive(Debug)]
pub(crate) struct Owed<T> {
    what: T,
    #[cfg(test)]
    open: leak::Open,
}

impl<T> Owed<T> {
    pub(crate) fn new(what: T) -> Self {
        Self {
            what,
            #[cfg(test)]
            open: leak::Open,
        }
    }

    /// What is owed, to read.
    pub(crate) fn peek(&self) -> &T {
        &self.what
    }

    fn end(self) -> T {
        #[cfg(test)]
        std::mem::forget(self.open);
        self.what
    }

    /// The edge takes it.
    pub(crate) fn taken(self) -> T {
        self.end()
    }

    /// It is not served, and the owner is told so with an error.
    pub(crate) fn refused(self) {
        self.end();
    }

    /// It goes with the link, as the contract says.
    pub(crate) fn abandoned(self) {
        self.end();
    }
}

#[cfg(test)]
pub(crate) mod leak {
    use std::cell::Cell;

    thread_local!(static LEAKS: Cell<usize> = const { Cell::new(0) });

    /// An obligation that has not ended. Dropping it counts a leak.
    #[derive(Debug)]
    pub(crate) struct Open;

    impl Drop for Open {
        fn drop(&mut self) {
            LEAKS.with(|leaks| leaks.set(leaks.get().saturating_add(1)));
        }
    }

    /// The obligations this thread dropped without ending them.
    pub(crate) fn leaks() -> usize {
        LEAKS.with(Cell::get)
    }
}
