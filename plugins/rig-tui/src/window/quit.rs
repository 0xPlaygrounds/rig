//! Quitting on a Mac: Cmd+Q, the menu, the Dock and a logout have AppKit end the program at once. Winit
//! lets it, and Rig would end without stopping its agents or telling the launcher. Here AppKit waits while
//! Rig ends as by `/quit`.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, Ordering};

use bevy_app::OnAppExitSystems;
use bevy_app::prelude::*;
use bevy_ecs::prelude::*;
use bevy_ecs::system::NonSendMarker;
use objc2::ffi::class_addMethod;
use objc2::runtime::{AnyClass, AnyObject, Imp, Sel};
use objc2::{MainThreadMarker, sel};
use objc2_app_kit::NSApplication;
use rig_ecs::tasks::Wake;
use rig_harness::prelude::{Exit, ExitReason};

/// Rig was asked to end, and this wakes it.
static ASKED: AtomicBool = AtomicBool::new(false);
static WAKE: OnceLock<Wake> = OnceLock::new();

pub(super) fn add(app: &mut App) {
    app.add_systems(Startup, answer)
        .add_systems(
            First,
            (|mut commands: Commands| commands.trigger(Exit(ExitReason::Quit)))
                .run_if(|| ASKED.swap(false, Ordering::Relaxed)),
        )
        .add_systems(
            Last,
            agree.after(OnAppExitSystems).run_if(on_message::<AppExit>),
        );
}

/// Has winit's delegate answer AppKit, which asks it for its methods as it is set.
fn answer(wake: Res<Wake>, _: NonSendMarker) {
    let class = AnyClass::get(c"WinitApplicationDelegate");
    let (Some(class), Some(first)) = (class, MainThreadMarker::new()) else {
        return;
    };
    WAKE.get_or_init(|| wake.clone());
    let (class, name) = (
        std::ptr::from_ref(class).cast_mut(),
        sel!(applicationShouldTerminate:),
    );
    // SAFETY: the method takes an object and gives an `NSUInteger`, as its types say.
    unsafe {
        let asked = std::mem::transmute::<
            extern "C-unwind" fn(&AnyObject, Sel, *mut AnyObject) -> usize,
            Imp,
        >(should_terminate);
        class_addMethod(class, name, asked, c"Q@:@".as_ptr());
    }
    let app = NSApplication::sharedApplication(first);
    app.setDelegate(app.delegate().as_deref());
}

extern "C-unwind" fn should_terminate(_: &AnyObject, _: Sel, _: *mut AnyObject) -> usize {
    ASKED.store(true, Ordering::Relaxed);
    if let Some(wake) = WAKE.get() {
        wake.wake();
    }
    // `NSTerminateLater`, until `agree`.
    2
}

/// Rig has ended all that is its own.
fn agree(_: NonSendMarker) {
    if let Some(first) = MainThreadMarker::new() {
        NSApplication::sharedApplication(first).replyToApplicationShouldTerminate(true);
    }
}
