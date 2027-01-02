//! Noticing the person at the computer.
//!
//! The system's `Ear` says when the mouse or keyboard are used, and this decides whose use it was.
//! Where the system marks an agent's own input, all else is the person's. Where it does not, a touch
//! is theirs when it comes while the agent does nothing, or when input does not fall quiet after the
//! agent's own. Nothing here knows which key it was.

use std::sync::{Condvar, Mutex, OnceLock, PoisonError};
use std::thread;
use std::time::{Duration, Instant};

use crate::screen::lock;

/// How long without input counts as quiet.
pub const QUIET: Duration = Duration::from_millis(150);
/// How much later than that the system may say so.
const LATE: Duration = Duration::from_millis(350);
/// How long a system that is busy may take to answer, and how soon after that it says what is due.
const BUSY: Duration = Duration::from_secs(3);
const DUE: Duration = Duration::from_millis(50);

pub const TAKEN: &str = "the user touched the mouse or keyboard and has their computer back; do not \
    use it again until they ask";

struct Heard {
    /// When input last fell quiet, unless it was used since.
    quiet: Option<Instant>,
    /// When it was last used.
    used: Instant,
    /// The agent has not begun yet, so nothing stops it.
    greeting: bool,
    /// The agent's own input is under way.
    acting: bool,
    /// The person touched something, or the agent let go.
    over: bool,
    taken: bool,
    /// How often the system answered.
    answers: u32,
}

pub struct Person {
    heard: Mutex<Heard>,
    changed: Condvar,
    /// Whether the agent's own input is never heard here.
    told_apart: bool,
    /// Asks the system for an answer, after all it has to say until then.
    asks: OnceLock<Box<dyn Fn() + Send + Sync>>,
    /// Told when they take their computer back.
    on_taken: Box<dyn Fn() + Send + Sync>,
}

impl Person {
    /// `on_taken` is called when they take their computer back.
    pub fn new(told_apart: bool, on_taken: impl Fn() + Send + Sync + 'static) -> Self {
        let heard = Heard {
            quiet: None,
            used: Instant::now(),
            greeting: true,
            acting: false,
            over: false,
            taken: false,
            answers: 0,
        };
        Self {
            heard: Mutex::new(heard),
            changed: Condvar::new(),
            told_apart,
            asks: OnceLock::new(),
            on_taken: Box::new(on_taken),
        }
    }

    /// Has `asks` ask the system for an answer, which [`answer`](Self::answer) is then told.
    #[cfg(any(test, target_os = "linux"))]
    pub fn ask_by(&self, asks: impl Fn() + Send + Sync + 'static) {
        self.asks.set(Box::new(asks)).ok();
    }

    /// The system answered.
    #[cfg(any(test, target_os = "linux"))]
    pub fn answer(&self) {
        let mut heard = lock(&self.heard);
        heard.answers = heard.answers.wrapping_add(1);
        drop(heard);
        self.changed.notify_all();
    }

    /// Waits for the system to say all that it had to until now; whether it did.
    fn hears_all(&self) -> bool {
        let Some(asks) = self.asks.get() else {
            return false;
        };
        let before = lock(&self.heard).answers;
        asks();
        self.until(BUSY, |heard| heard.answers != before)
    }

    /// The person has their computer back, if it was not over yet; whether it was not.
    fn take_back(&self) -> bool {
        let mut heard = lock(&self.heard);
        let theirs = !heard.over;
        heard.over = true;
        heard.taken |= theirs;
        drop(heard);
        if theirs {
            (self.on_taken)();
        }
        theirs
    }

    /// Input was used, or else fell `quiet`. Whether the person thereby took their computer back.
    pub fn hear(&self, quiet: bool) -> bool {
        let mut heard = lock(&self.heard);
        let now = Instant::now();
        heard.quiet = quiet.then_some(now);
        if !quiet {
            heard.used = now;
        }
        let own = heard.acting && !self.told_apart;
        let theirs = !quiet && !own && !heard.greeting;
        drop(heard);
        let taken = theirs && self.take_back();
        self.changed.notify_all();
        taken
    }

    /// Whether the person took their computer back.
    pub fn has_taken(&self) -> bool {
        lock(&self.heard).taken
    }

    /// Fails once the person touched something or the agent let go.
    pub fn check(&self) -> Result<(), String> {
        if lock(&self.heard).over {
            Err(TAKEN.to_owned())
        } else {
            Ok(())
        }
    }

    /// Ends whatever the agent still does.
    pub fn let_go(&self) {
        lock(&self.heard).over = true;
        self.changed.notify_all();
    }

    /// Waits until `done` holds, for at most `limit`; whether it does.
    fn until(&self, limit: Duration, done: impl Fn(&Heard) -> bool) -> bool {
        let heard = lock(&self.heard);
        let waited = self
            .changed
            .wait_timeout_while(heard, limit, |heard| !done(heard));
        let (heard, _) = waited.unwrap_or_else(PoisonError::into_inner);
        done(&heard)
    }

    /// Waits for a quiet moment to begin in: a hand on its way from the keyboard is no refusal.
    /// What comes after it is.
    pub fn greet(&self, limit: Duration) -> Result<(), String> {
        let quiet = if self.told_apart {
            self.unused(limit)
        } else {
            self.until(limit, |heard| heard.quiet.is_some())
        };
        lock(&self.heard).greeting = false;
        if quiet {
            Ok(())
        } else {
            Err("the user is using the mouse or keyboard; ask them to let you have it".to_owned())
        }
    }

    /// Waits until nobody used the input for a moment, for at most `limit`; whether nobody did.
    fn unused(&self, limit: Duration) -> bool {
        let begun = Instant::now();
        loop {
            let left = QUIET.saturating_sub(lock(&self.heard).used.max(begun).elapsed());
            if left.is_zero() || begun.elapsed() > limit {
                return left.is_zero();
            }
            thread::sleep(left);
        }
    }

    /// Before the agent's own input.
    pub fn begin(&self) -> Result<(), String> {
        self.check()?;
        lock(&self.heard).acting = true;
        Ok(())
    }

    /// Waits until the agent's input fell quiet. If it does not, someone else's goes on.
    pub fn rest(&self) -> Result<(), String> {
        if self.told_apart {
            return self.check();
        }
        // What it says from here on is of the agent's input, and not late news from before.
        let sure = self.hears_all();
        let last = Instant::now();
        let quiet = |heard: &Heard| {
            let since = |at: Instant| sure || at + LATE > last + QUIET + LATE / 2;
            heard.over || heard.quiet.is_some_and(since)
        };
        // A system that is busy says it late, but not after it answered.
        if !self.until(QUIET + LATE, quiet) && !(self.hears_all() && self.until(DUE, quiet)) {
            self.take_back();
        }
        self.check()
    }

    /// After the agent's own input.
    pub fn end(&self) {
        lock(&self.heard).acting = false;
    }

    /// Waits for `time` while the agent holds something down, or until the person touches
    /// something.
    pub fn wait(&self, time: Duration) -> Result<(), String> {
        if self.told_apart {
            self.until(time, |heard| heard.over);
            return self.check();
        }
        if time <= QUIET + LATE {
            thread::sleep(time);
            return self.check();
        }
        let begun = Instant::now();
        self.rest()?;
        lock(&self.heard).acting = false;
        self.until(time.saturating_sub(begun.elapsed()), |heard| heard.over);
        self.begin()
    }
}

#[cfg(test)]
mod tests;
