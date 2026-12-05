//! The close of a link: the status asked for, when the close began, how a
//! link that is gone ended, and the three permits a close cannot go on
//! without. A permit is a value with a private field, alone in a module
//! with the one check that makes it, and the step it guards takes it as
//! an argument: [`Within`] for every act of a hand-over, [`Flushed`] for
//! the edge's shutdown, and [`Settled`] for a close that reports success.

use std::time::Duration;

use super::units::{At, Owed};
use crate::error::LinkError;
use crate::link::Close;

pub(crate) use flushed::Flushed;
pub(crate) use verdict::{How, Settled, verdict};
pub(crate) use within::Within;

/// How a link that is gone ended.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Gone {
    /// Its close settled in order.
    Settled,
    /// The session never had it open: the dial failed, or the session let go of the dial first.
    Unopened,
    /// It opened, and was dropped with no close that settled.
    Dropped,
}

/// The close of the whole link, as far as it got. A status that was asked
/// for is owed from the call that gave it until the link is gone.
#[derive(Debug, Default)]
pub(crate) enum Closing {
    /// Nobody asked.
    #[default]
    No,
    /// Asked for, with this status. `began`: when its first hand-over saw
    /// it, from which its bound runs; `None` until then.
    Asked {
        status: Option<Owed<Close>>,
        began: Option<At>,
    },
    /// The link is gone. `status`: one was asked for, and was taken by the
    /// edge or went with the link.
    Ended { status: bool },
}

/// What became of a close's status when its link went.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Fate {
    /// The edge's shutdown took it.
    Taken,
    /// It went with the link.
    Abandoned,
}

impl Closing {
    /// Ask for a close. The first call decides the status.
    pub(crate) fn ask(&mut self, status: Option<Close>) {
        match self {
            Self::No => {
                let (status, began) = (status.map(Owed::new), None);
                *self = Self::Asked { status, began };
            }
            Self::Asked { .. } | Self::Ended { .. } => {}
        }
    }

    pub(crate) fn asked(&self) -> bool {
        match self {
            Self::No => false,
            Self::Asked { .. } | Self::Ended { .. } => true,
        }
    }

    /// The status to shut the edge down with.
    pub(crate) fn status(&self) -> Option<&Close> {
        match self {
            Self::Asked { status, .. } => status.as_ref().map(Owed::peek),
            Self::No | Self::Ended { .. } => None,
        }
    }

    /// Whether a status was asked for.
    pub(crate) fn owes_status(&self) -> bool {
        match self {
            Self::Asked { status, .. } => status.is_some(),
            Self::Ended { status } => *status,
            Self::No => false,
        }
    }

    /// The close's bound at `now`, the time of the event in hand. A close
    /// begins at the first check that sees it, and is over once `stuck` has
    /// passed since. The permit is for one act.
    pub(crate) fn check(&mut self, now: At, stuck: Option<Duration>) -> Result<Within, LinkError> {
        let began = match self {
            Self::No | Self::Ended { .. } => None,
            Self::Asked { began, .. } => Some(*began.get_or_insert(now)),
        };
        within::check(began, now, stuck)
    }

    /// When the bound of a close that began passes. One past what a
    /// `Duration` holds has no time.
    pub(crate) fn bound(&self, stuck: Option<Duration>) -> Option<At> {
        match self {
            Self::Asked { began, .. } => began
                .zip(stuck)
                .and_then(|(began, stuck)| began.after(stuck)),
            Self::No | Self::Ended { .. } => None,
        }
    }

    /// The link is gone: a status that was asked for ends as `fate` says.
    pub(crate) fn end(&mut self, fate: Fate) {
        let status = match std::mem::take(self) {
            Self::No => return,
            Self::Asked { status, .. } => status,
            Self::Ended { status } => {
                *self = Self::Ended { status };
                return;
            }
        };
        *self = Self::Ended {
            status: status.is_some(),
        };
        match (status, fate) {
            (Some(status), Fate::Taken) => drop(status.taken()),
            (Some(status), Fate::Abandoned) => status.abandoned(),
            (None, Fate::Taken | Fate::Abandoned) => {}
        }
    }
}

mod within {
    use std::time::Duration;

    use super::super::units::At;
    use crate::error::LinkError;

    /// A close is inside its bound, or none was asked for. Only [`check`] makes one.
    #[must_use = "a hand-over's next act takes the permit"]
    #[derive(Debug)]
    pub(crate) struct Within(());

    /// The bound at `now` of a close that `began`, or of no close.
    pub(super) fn check(
        began: Option<At>,
        now: At,
        stuck: Option<Duration>,
    ) -> Result<Within, LinkError> {
        let spent = began.and_then(|began| stuck.filter(|bound| now.since(began) >= *bound));
        match spent {
            Some(bound) => Err(LinkError::CloseTimedOut(bound)),
            None => Ok(Within(())),
        }
    }
}

mod flushed {
    use std::task::Poll;

    use crate::error::ProviderError;

    /// The edge's flush of what it took returned. Only [`Flushed::of`] makes one.
    #[derive(Debug)]
    pub(crate) struct Flushed(());

    impl Flushed {
        /// What a flush answered: the permit when it returned, none while it is
        /// pending, or its error.
        pub(crate) fn of(
            flushed: Poll<Result<(), ProviderError>>,
        ) -> Result<Option<Self>, ProviderError> {
            match flushed {
                Poll::Ready(Ok(())) => Ok(Some(Self(()))),
                Poll::Pending => Ok(None),
                Poll::Ready(Err(error)) => Err(error),
            }
        }
    }
}

mod verdict {
    use super::{Flushed, Gone};
    use crate::error::{LinkError, ProviderError};

    /// A link ended in order, or never opened with nothing owed. Only
    /// [`verdict`] makes one.
    #[derive(Debug)]
    pub(crate) struct Settled(());

    /// How a link came to its end without failing first.
    pub(crate) enum How {
        /// The edge's shutdown answered, asked for after its flush returned.
        Shut(Flushed, Result<(), ProviderError>),
        /// A plain reply: it has nothing to shut down, and nowhere to put a
        /// status, a frame or a lane end. `status`: one was asked for.
        /// `waits`: the session holds a frame or a lane end for the edge.
        Plain { status: bool, waits: bool },
        /// The link was gone already. `owed`: a reliable frame is queued or a
        /// status was asked for, and nothing can take either.
        Gone { gone: Gone, owed: bool },
    }

    /// Whether a close succeeded. This is the one place that says so.
    pub(crate) fn verdict(how: How) -> Result<Settled, ProviderError> {
        let unsupported = |what| Err(LinkError::unsupported(what).into());
        match how {
            How::Shut(_flushed, Ok(())) => Ok(Settled(())),
            How::Shut(_flushed, Err(error)) => Err(error),
            How::Plain { status: true, .. } => unsupported("a close status on a plain reply"),
            How::Plain { waits: true, .. } => {
                unsupported("a frame or a lane end that waits on a plain reply")
            }
            How::Plain { .. } => Ok(Settled(())),
            How::Gone { gone, owed } => match gone {
                Gone::Settled => Ok(Settled(())),
                Gone::Unopened if !owed => Ok(Settled(())),
                Gone::Unopened => unsupported(
                    "a close with a reliable frame or a status on a link that never opened",
                ),
                Gone::Dropped => unsupported("a close of a link that was dropped without settling"),
            },
        }
    }
}
