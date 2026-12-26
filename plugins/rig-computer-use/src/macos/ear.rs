//! Hearing that someone uses the computer, through an event tap that only listens.

use std::ffi::c_void;
use std::ptr::NonNull;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::channel;
use std::thread;

use objc2_core_foundation::{CFMachPort, CFRetained, CFRunLoop, kCFRunLoopDefaultMode};
use objc2_core_graphics::{
    CGEvent, CGEventField, CGEventTapLocation, CGEventTapOptions, CGEventTapPlacement,
    CGEventTapProxy, CGEventType,
};

use super::MARK;
use crate::person::Person;
use crate::screen::{START, text};

/// What counts as a touch. Letting go of a key or button does not: it may have been down since
/// before the agent began.
const TOUCHES: [CGEventType; 10] = [
    CGEventType::MouseMoved,
    CGEventType::LeftMouseDown,
    CGEventType::LeftMouseDragged,
    CGEventType::RightMouseDown,
    CGEventType::RightMouseDragged,
    CGEventType::OtherMouseDown,
    CGEventType::OtherMouseDragged,
    CGEventType::ScrollWheel,
    CGEventType::KeyDown,
    CGEventType::FlagsChanged,
];

/// Listens until it is dropped.
pub struct Ear(Arc<AtomicBool>);

struct Listener {
    person: Arc<Person>,
    taken: Box<dyn Fn() + Send>,
    /// macOS turned the tap off, as it does with one that once took long to answer.
    off: AtomicBool,
}

impl Ear {
    /// Listens for `person`. `taken` is called when they take their computer back.
    pub fn listen(person: Arc<Person>, taken: impl Fn() + Send + 'static) -> Result<Self, String> {
        let over = Arc::new(AtomicBool::new(false));
        let ended = over.clone();
        let (ready, started) = channel();
        thread::Builder::new()
            .name("computer-person".to_owned())
            .spawn(move || {
                let listener = Listener {
                    person,
                    taken: Box::new(taken),
                    off: AtomicBool::new(false),
                };
                let Some(port) = tap(&listener) else {
                    ready.send(false).ok();
                    return;
                };
                ready.send(true).ok();
                // SAFETY: a constant of the system's.
                let mode = unsafe { kCFRunLoopDefaultMode };
                while !ended.load(Ordering::Relaxed) {
                    CFRunLoop::run_in_mode(mode, 0.25, false);
                    if listener.off.swap(false, Ordering::Relaxed) {
                        CGEvent::tap_enable(&port, true);
                    }
                }
                // No event comes after this, so the listener may go.
                port.invalidate();
            })
            .map_err(text)?;
        match started.recv_timeout(START) {
            Ok(true) => Ok(Self(over)),
            _ => Err("macOS does not let Rig hear when someone uses the computer".to_owned()),
        }
    }
}

impl Drop for Ear {
    fn drop(&mut self) {
        self.0.store(true, Ordering::Relaxed);
    }
}

/// A tap on this thread's run loop that tells `listener`, which must outlive it.
fn tap(listener: &Listener) -> Option<CFRetained<CFMachPort>> {
    let kinds = TOUCHES
        .iter()
        .fold(0, |mask, kind| mask | (1_u64 << kind.0));
    // SAFETY: `heard` is a callback of the kind asked for, and reads `listener` only while the tap is
    // valid, which is no longer than `listener` lives.
    let port = unsafe {
        CGEvent::tap_create(
            CGEventTapLocation::SessionEventTap,
            CGEventTapPlacement::HeadInsertEventTap,
            CGEventTapOptions::ListenOnly,
            kinds,
            Some(heard),
            std::ptr::from_ref(listener).cast_mut().cast(),
        )
    }?;
    let source = CFMachPort::new_run_loop_source(None, Some(&port), 0)?;
    // SAFETY: a constant of the system's.
    let mode = unsafe { kCFRunLoopDefaultMode };
    CFRunLoop::current()?.add_source(Some(&source), mode);
    Some(port)
}

unsafe extern "C-unwind" fn heard(
    _: CGEventTapProxy,
    kind: CGEventType,
    event: NonNull<CGEvent>,
    listener: *mut c_void,
) -> *mut CGEvent {
    // SAFETY: it is what `tap` was given, which lives as long as the tap.
    let listener = unsafe { &*listener.cast::<Listener>() };
    if TOUCHES.contains(&kind) {
        // SAFETY: the system hands over a valid event for the length of this call.
        let event = unsafe { event.as_ref() };
        let mark = CGEvent::integer_value_field(Some(event), CGEventField::EventSourceUserData);
        if mark != MARK && listener.person.hear(false) {
            (listener.taken)();
        }
    } else {
        // The only other kinds there are say that it was turned off.
        listener.off.store(true, Ordering::Relaxed);
    }
    event.as_ptr()
}
