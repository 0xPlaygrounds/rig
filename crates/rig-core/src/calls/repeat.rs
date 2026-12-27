//! The rule for repeats: may a change run that equals an earlier one? It is one function of
//! what is known, so that another rule can take its place.

use std::time::Duration;

/// How close together equal calls come that are all wanted. Measured on Gemini Live: where one
/// was wanted, two never came within 20 ms, 0 of 263.
pub(super) const TOGETHER: Duration = Duration::from_millis(20);

/// How long after something was sent a call may still be made without knowing it. A guess.
const BLIND: Duration = Duration::from_millis(500);

/// The earlier change, as the model that asks may know it.
pub(super) struct First {
    /// It was asked for in the same breath.
    pub(super) together: bool,
    /// The wire proves that the reply that asks has read what became of it, or its model was
    /// told of it in the setup of the connection.
    pub(super) read: bool,
    /// When its end was last sent on this connection, and the person did not speak over it.
    pub(super) sent: Option<Duration>,
    /// When a call was last refused because of it, on the same terms.
    pub(super) refused: Option<Duration>,
}

/// What a call quoted for [`super::AFTER`], against the keys of the action.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Quote {
    /// Its tool takes no key.
    Unasked,
    /// It gave none, or one that belongs to nothing here.
    Nothing,
    /// The key of the latest step, sent and unused.
    Fresh,
    /// A key that was used.
    Spent,
    /// A key that another call of the same breath has just used. One key opens one run.
    Taken,
}

/// Whether the change is a wish of its own. If not, it waits for the end of the earlier one
/// and is refused with that.
pub(super) fn may_run(first: &First, quote: Quote, now: Duration) -> bool {
    let known = |at: Option<Duration>| at.is_some_and(|at| at + BLIND <= now);
    quote != Quote::Taken && first.together
        || match quote {
            Quote::Fresh => true,
            // That it has heard of the first does not say that it wants another.
            Quote::Nothing | Quote::Spent | Quote::Taken => false,
            // Without a key the model can only ask again.
            Quote::Unasked => first.read || known(first.sent) || known(first.refused),
        }
}
