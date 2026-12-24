//! The seat with its compile-time test doors open: `--replay FIFO SYSFS` feeds raw evdev
//! records as the device at a sysfs path, `--elements FILE` scripts the accessibility tree and
//! `--panic-after-ms N` panics in the middle of whatever is held. Headless outputs only.

use rig_companion_seat::a11y::Scripted;
use rig_companion_seat::evdev::Monitor;
use rig_companion_seat::seat::{Config, Doors, run};

fn main() -> std::process::ExitCode {
    let mut args = std::env::args().skip(1);
    let (mut rest, mut doors) = (Vec::new(), Doors::default());
    while let Some(arg) = args.next() {
        let mut value = || args.next().expect("a value");
        match arg.as_str() {
            "--replay" => {
                let (fifo, sysfs) = (value(), value());
                let monitor = Monitor::replay(fifo.as_ref(), sysfs.as_ref()).expect("a FIFO");
                doors.monitor = Some(monitor);
            }
            "--elements" => doors.a11y = Some(Box::new(Scripted(value().into()))),
            "--panic-after-ms" => doors.panic_after_ms = value().parse().ok(),
            _ => rest.push(arg),
        }
    }
    let config = Config::parse(rest.into_iter()).expect("seat arguments");
    assert!(!config.live, "the test doors never open on a live desktop");
    run(config, doors).into()
}
