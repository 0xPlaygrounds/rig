//! Quitting on a Mac: Cmd+Q, the menu, the Dock and a logout have AppKit end the program at once. Winit
//! lets it, and Rig would end without stopping its agents or telling the launcher. Here AppKit waits while
//! Rig ends as by `/quit`, for [`STOP_WAIT`] at most.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread;

use bevy_app::MainScheduleOrder;
use bevy_app::prelude::*;
use bevy_ecs::prelude::*;
use bevy_ecs::schedule::ScheduleLabel;
use bevy_ecs::system::NonSendMarker;
use objc2::ffi::class_addMethod;
use objc2::rc::Retained;
use objc2::runtime::{AnyClass, AnyObject, Imp, Sel};
use objc2::{MainThreadMarker, sel};
use objc2_app_kit::{
    NSApplication, NSApplicationActivationOptions, NSRunningApplication, NSWorkspace,
};
use rig_ecs::tasks::Wake;
use rig_harness::harness_protocol::{SIGNAL_EXIT_CODE, STOP_WAIT};
use rig_harness::prelude::{Exit, ExitReason};

/// Rig was asked to end, and this wakes it.
static ASKED: AtomicBool = AtomicBool::new(false);
static WAKE: OnceLock<Wake> = OnceLock::new();

/// The program that was in front as Rig started, such as the terminal it was started from.
#[derive(Resource)]
struct Before(Retained<NSRunningApplication>);

/// The very end of a frame, once the exit frame has saved the session too.
#[derive(ScheduleLabel, Debug, Clone, PartialEq, Eq, Hash)]
struct End;

pub(super) fn add(app: &mut App) {
    if let Some(mut order) = app.world_mut().get_resource_mut::<MainScheduleOrder>() {
        order.labels.push(End.intern());
    }
    if let Some(front) = NSWorkspace::sharedWorkspace().frontmostApplication() {
        app.insert_resource(Before(front));
    }
    app.add_systems(Startup, answer)
        .add_systems(
            First,
            (|mut commands: Commands| commands.trigger(Exit(ExitReason::Quit))).run_if(
                |mut told: Local<bool>| {
                    ASKED.load(Ordering::Relaxed) && !std::mem::replace(&mut *told, true)
                },
            ),
        )
        .add_systems(End, agree.run_if(on_message::<AppExit>));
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
    if !ASKED.swap(true, Ordering::Relaxed) {
        // As the launcher does with an agent that does not end: a logout must not wait for ever.
        thread::spawn(|| {
            thread::sleep(STOP_WAIT);
            std::process::exit(SIGNAL_EXIT_CODE.into());
        });
    }
    if let Some(wake) = WAKE.get() {
        wake.wake();
    }
    // `NSTerminateLater`, until `agree`.
    2
}

/// Rig has ended and saved all that is its own. It gives the front back, which macOS else gives to a
/// program of its choice, and lets AppKit go on, which may end the program at once.
fn agree(before: Option<Res<Before>>, _: NonSendMarker) {
    let Some(first) = MainThreadMarker::new() else {
        return;
    };
    let app = NSApplication::sharedApplication(first);
    if let Some(before) = before.filter(|_| app.isActive()) {
        app.yieldActivationToApplication(&before.0);
        let rig = NSRunningApplication::currentApplication();
        let options = NSApplicationActivationOptions::empty();
        before.0.activateFromApplication_options(&rig, options);
    }
    app.replyToApplicationShouldTerminate(true);
}
