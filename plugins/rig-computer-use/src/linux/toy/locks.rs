//! When nobody sits before the computer any more: its screen is locked, or it goes to sleep.

use std::sync::Arc;
use std::thread;

use zbus::blocking::{Connection, Proxy};

/// Calls `gone` each time. Where nobody says so, it is never called.
pub fn follow(gone: impl Fn() + Send + Sync + 'static) {
    let gone = Arc::new(gone);
    type Connects = fn() -> zbus::Result<Connection>;
    let tells: [(Connects, [&str; 4]); 2] = [
        (
            Connection::system,
            [
                "org.freedesktop.login1",
                "/org/freedesktop/login1",
                "org.freedesktop.login1.Manager",
                "PrepareForSleep",
            ],
        ),
        (
            Connection::session,
            [
                "org.freedesktop.ScreenSaver",
                "/org/freedesktop/ScreenSaver",
                "org.freedesktop.ScreenSaver",
                "ActiveChanged",
            ],
        ),
    ];
    for (connects, [service, path, interface, signal]) in tells {
        let gone = gone.clone();
        thread::spawn(move || -> zbus::Result<()> {
            let bus = connects()?;
            let told = Proxy::new(&bus, service, path, interface)?.receive_signal(signal)?;
            for told in told {
                if told.body().deserialize::<bool>().is_ok_and(|begins| begins) {
                    gone();
                }
            }
            Ok(())
        });
    }
}
