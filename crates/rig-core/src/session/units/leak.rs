//! A count of the obligations a test dropped without ending them.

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
