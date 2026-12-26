//! Hearing that someone uses the computer, through `ext-idle-notify`.
//!
//! The compositor tells any program when the mouse and keyboard have been idle for a while and
//! when they are used again. It counts an agent's input too. This reads no device, and none of it
//! says which key it was.

use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread;

use wayland_client::globals::GlobalListContents;
use wayland_client::protocol::{wl_registry::WlRegistry, wl_seat::WlSeat};
use wayland_client::{Connection, Dispatch, Proxy, QueueHandle, delegate_noop};
use wayland_protocols::ext::idle_notify::v1::client::{
    ext_idle_notification_v1::{Event, ExtIdleNotificationV1},
    ext_idle_notifier_v1::ExtIdleNotifierV1,
};

use super::connect;
use crate::person::{Person, QUIET};
use crate::screen::text;

/// Listens until it is dropped.
pub struct Ear {
    over: Arc<AtomicBool>,
    /// To wake the thread that listens.
    connection: Connection,
}

impl Ear {
    /// Listens to the compositor at `socket`, or else the person's own, for `person`. `taken` is
    /// called when they take their computer back.
    pub fn listen(
        socket: Option<&Path>,
        person: Arc<Person>,
        taken: impl Fn() + Send + 'static,
    ) -> Result<Self, String> {
        let (globals, mut queue) = connect::<Listener>(socket)?;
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
        let over = Arc::new(AtomicBool::new(false));
        let ended = over.clone();
        let mut listener = Listener {
            person,
            taken: Box::new(taken),
        };
        thread::Builder::new()
            .name("computer-person".to_owned())
            .spawn(move || {
                while queue.blocking_dispatch(&mut listener).is_ok()
                    && !ended.load(Ordering::Relaxed)
                {}
            })
            .map_err(text)?;
        Ok(Self { over, connection })
    }
}

impl Drop for Ear {
    fn drop(&mut self) {
        self.over.store(true, Ordering::Relaxed);
        // An answer to this wakes the thread.
        let request = wayland_client::protocol::wl_display::Request::Sync {};
        let _ = self.connection.send_request(
            &self.connection.display(),
            request,
            Some(Arc::new(Nothing)),
        );
        let _ = self.connection.flush();
    }
}

/// Takes the answer to [`Ear`]'s last request.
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

struct Listener {
    person: Arc<Person>,
    taken: Box<dyn Fn() + Send>,
}

impl Dispatch<ExtIdleNotificationV1, ()> for Listener {
    fn event(
        listener: &mut Self,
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
        if listener.person.hear(quiet) {
            (listener.taken)();
        }
    }
}

impl Dispatch<WlRegistry, GlobalListContents> for Listener {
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

delegate_noop!(Listener: ignore WlSeat);
delegate_noop!(Listener: ExtIdleNotifierV1);
