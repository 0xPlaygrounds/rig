//! Noticing the person at the computer.
//!
//! The compositor tells any program when the mouse and keyboard have been idle for a while and
//! when they are used again. It counts an agent's input too, so a touch is the person's when it
//! comes while the agent does nothing, or when input does not fall quiet after the agent's own.
//! Nothing here reads a device, and none of it says which key it was.

use std::path::Path;
use std::sync::{Arc, Condvar, Mutex, PoisonError};
use std::thread;
use std::time::{Duration, Instant};

use wayland_client::globals::GlobalListContents;
use wayland_client::protocol::{wl_callback::WlCallback, wl_registry::WlRegistry, wl_seat::WlSeat};
use wayland_client::{Connection, Dispatch, Proxy, QueueHandle, delegate_noop};
use wayland_protocols::ext::idle_notify::v1::client::{
    ext_idle_notification_v1::{Event, ExtIdleNotificationV1},
    ext_idle_notifier_v1::ExtIdleNotifierV1,
};

use crate::screen::{connect, lock, text};

/// How long without input counts as quiet.
const QUIET: Duration = Duration::from_millis(150);
/// How much later than that the compositor may say so.
const LATE: Duration = Duration::from_millis(350);

pub const TAKEN: &str = "the user touched the mouse or keyboard and has their computer back; do not \
    use it again until they ask";

#[derive(Default)]
struct Heard {
    /// When input last fell quiet, unless it was used since.
    quiet: Option<Instant>,
    /// The agent's own input is under way.
    acting: bool,
    /// The person touched something, or the agent let go.
    over: bool,
    taken: bool,
}

pub struct Person {
    heard: Mutex<Heard>,
    changed: Condvar,
    /// To end the thread that listens.
    connection: Connection,
}

impl Person {
    /// Listens to the compositor at `socket`, or else the person's own. `taken` is called when
    /// they touch something.
    pub fn listen(
        socket: Option<&Path>,
        taken: impl Fn() + Send + 'static,
    ) -> Result<Arc<Self>, String> {
        let (globals, mut queue) = connect::<Ear>(socket)?;
        let handle = queue.handle();
        let seat: WlSeat = globals.bind(&handle, 1..=1, ()).map_err(text)?;
        let notifier: ExtIdleNotifierV1 = globals
            .bind(&handle, 1..=2, ())
            .map_err(|_| "the compositor does not say when someone uses the computer".to_owned())?;
        let after = QUIET.as_millis() as u32;
        // The newer one also hears them while a video keeps the screen on.
        if notifier.version() >= 2 {
            notifier.get_input_idle_notification(after, &seat, &handle, ());
        } else {
            notifier.get_idle_notification(after, &seat, &handle, ());
        }
        let connection = Connection::from_backend(
            notifier
                .backend()
                .upgrade()
                .ok_or("the compositor went away")?,
        );
        let person = Arc::new(Self {
            heard: Mutex::default(),
            changed: Condvar::new(),
            connection,
        });
        let mut ear = Ear {
            person: Arc::downgrade(&person),
            taken: Box::new(taken),
        };
        thread::Builder::new()
            .name("computer-person".to_owned())
            .spawn(move || while queue.blocking_dispatch(&mut ear).is_ok() && ear.is_needed() {})
            .map_err(text)?;
        Ok(person)
    }

    fn hear(&self, quiet: bool) -> bool {
        let mut heard = lock(&self.heard);
        heard.quiet = quiet.then(Instant::now);
        let theirs = !quiet && !heard.acting && !heard.over;
        if theirs {
            heard.over = true;
            heard.taken = true;
        }
        drop(heard);
        self.changed.notify_all();
        theirs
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
        lock(&self.heard).acting = true;
        let quiet = self.until(limit, |heard| heard.quiet.is_some());
        lock(&self.heard).acting = false;
        if quiet {
            Ok(())
        } else {
            Err("the user is using the mouse or keyboard; ask them to let you have it".to_owned())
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
        let last = Instant::now();
        let quiet = |heard: &Heard| {
            heard.over
                || heard
                    .quiet
                    .is_some_and(|at| at + LATE > last + QUIET + LATE / 2)
        };
        if !self.until(QUIET + LATE, quiet) {
            let mut heard = lock(&self.heard);
            heard.over = true;
            heard.taken = true;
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

struct Ear {
    person: std::sync::Weak<Person>,
    taken: Box<dyn Fn() + Send>,
}

impl Ear {
    fn is_needed(&self) -> bool {
        self.person.strong_count() > 0
    }
}

impl Drop for Person {
    fn drop(&mut self) {
        // An answer to this wakes the thread, which then finds nobody left to tell.
        let _ = self.connection.display();
        let data = Arc::new(Nothing);
        let request = wayland_client::protocol::wl_display::Request::Sync {};
        let _ = self
            .connection
            .send_request(&self.connection.display(), request, Some(data));
        let _ = self.connection.flush();
    }
}

/// Takes the answer to [`Person`]'s last request.
struct Nothing;

impl wayland_client::backend::ObjectData for Nothing {
    fn event(
        self: Arc<Self>,
        _: &wayland_client::backend::Backend,
        _: wayland_client::backend::protocol::Message<
            wayland_client::backend::ObjectId,
            std::os::fd::OwnedFd,
        >,
    ) -> Option<Arc<dyn wayland_client::backend::ObjectData>> {
        None
    }

    fn destroyed(&self, _: wayland_client::backend::ObjectId) {}
}

impl Dispatch<ExtIdleNotificationV1, ()> for Ear {
    fn event(
        ear: &mut Self,
        _: &ExtIdleNotificationV1,
        event: Event,
        (): &(),
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
        let quiet = match event {
            Event::Idled => true,
            Event::Resumed => false,
            _ => return,
        };
        if ear
            .person
            .upgrade()
            .is_some_and(|person| person.hear(quiet))
        {
            (ear.taken)();
        }
    }
}

impl Dispatch<WlRegistry, GlobalListContents> for Ear {
    fn event(
        _: &mut Self,
        _: &WlRegistry,
        _: <WlRegistry as Proxy>::Event,
        _: &GlobalListContents,
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
    }
}

delegate_noop!(Ear: ignore WlSeat);
delegate_noop!(Ear: ignore WlCallback);
delegate_noop!(Ear: ExtIdleNotifierV1);
