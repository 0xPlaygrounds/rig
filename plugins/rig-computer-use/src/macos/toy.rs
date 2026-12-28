//! The fox's window on macOS: winit's own, as a panel that never makes Rig the active program.
//!
//! Winit and Bevy give it its surface, its input and its input methods. AppKit does here what they
//! lack: whom the keys and the mouse go to, what she is above, and her key.

use std::cell::{Cell, RefCell};
use std::ffi::c_void;
use std::ptr::{NonNull, null, null_mut};
use std::rc::Rc;
use std::time::{Duration, Instant};

use bevy::math::{DVec2, IVec2, Rect, Vec2};
use bevy::window::{PrimaryWindow, RawHandleWrapper, Window, WindowPosition};
use bevy::winit::{EventLoopProxy, EventLoopProxyWrapper, WinitUserEvent};
use bevy_ecs::system::NonSendMarker;
use block2::RcBlock;
use objc2::ffi::{class_replaceMethod, method_getTypeEncoding};
use objc2::rc::Retained;
use objc2::runtime::{AnyClass, AnyObject, Bool, Imp, Sel};
use objc2::{MainThreadMarker, msg_send, sel};
use objc2_app_kit::{
    NSApplication, NSApplicationActivationPolicy, NSEvent, NSEventMask, NSEventModifierFlags,
    NSEventType, NSScreen, NSView, NSWindow, NSWindowCollectionBehavior,
};
use objc2_core_graphics::{CGDisplayBounds, CGEventSource, CGEventSourceStateID, CGMainDisplayID};
use objc2_foundation::{NSPoint, NSRect, ns_string};
use raw_window_handle::RawWindowHandle;
use rig_basics::orchestrator::TalkKey;
use rig_harness::prelude::*;

use crate::fox::{MARGIN, SCALE, SIDE};
use crate::toy::{Did, FoxWindow, Mouse, Shown, Solid, ToySystems};

/// Above all other windows, the Dock and menus: a screen saver's level.
const LEVEL: isize = 1000;
/// How often a frame is made at most because the mouse moves somewhere.
const FRAME: Duration = Duration::from_millis(33);

thread_local! {
    /// Her window, which is only compared with.
    static HERS: Cell<*const AnyObject> = const { Cell::new(null()) };
    /// Whether her window may have the keys. AppKit asks at every click.
    static WRITES: Cell<bool> = const { Cell::new(false) };
}

fn is_hers(window: &AnyObject) -> bool {
    std::ptr::eq(window, HERS.get())
}

/// Every other window of winit's may have the keys, as winit has it.
extern "C-unwind" fn can_become_key(window: &AnyObject, _: Sel) -> Bool {
    Bool::new(!is_hers(window) || WRITES.get())
}

extern "C-unwind" fn can_become_main(window: &AnyObject, _: Sel) -> Bool {
    Bool::new(!is_hers(window))
}

/// What a panel says of itself that has the keys while another program is the active one.
extern "C-unwind" fn activates_nothing(window: &AnyObject, _: Sel) -> Bool {
    Bool::new(is_hers(window))
}

/// Has the window of [`FoxWindow`] do on macOS what `toy` says.
pub fn add(app: &mut App) {
    app.init_resource::<Mouse>()
        .add_message::<TalkKey>()
        .insert_non_send(Toy(None))
        .add_observer(hide)
        .add_systems(Startup, stay_out_of_the_dock)
        .add_systems(PreUpdate, tell)
        .add_systems(Last, (appear, obey).chain().in_set(ToySystems::System));
}

/// Winit makes a window key as it shows it. Hers shows once it is a panel, in [`appear`].
fn hide(added: On<Add<FoxWindow>>, mut windows: Query<&mut Window>) {
    if let Ok(mut window) = windows.get_mut(added.entity) {
        window.visible = false;
    }
}

/// In a terminal Rig is no program with a menu and a place in the Dock, as winit makes it.
fn stay_out_of_the_dock(
    own: Query<(), (With<PrimaryWindow>, Without<FoxWindow>)>,
    _: NonSendMarker,
) {
    if let Some(first) = MainThreadMarker::new().filter(|_| own.is_empty()) {
        let app = NSApplication::sharedApplication(first);
        app.setActivationPolicy(NSApplicationActivationPolicy::Accessory);
    }
}

/// Her window on the screen, if there is one.
struct Toy(Option<Panel>);

struct Panel {
    reach: Rc<Reach>,
    /// Kept for as long as they are to listen.
    monitors: Vec<Retained<AnyObject>>,
    /// The key that calls her, while she may be, and the one to talk.
    key: Option<HotKey>,
    _talk: HotKey,
    _ear: Ear,
    /// Rig's own window, if that had the keys as the line opened.
    before: Option<Retained<NSWindow>>,
}

/// What AppKit needs between two frames.
struct Reach {
    window: Retained<NSWindow>,
    /// As in [`Solid`].
    solid: RefCell<Vec<Rect>>,
    called: Cell<bool>,
    talk: RefCell<Vec<TalkKey>>,
    wake: EventLoopProxy<WinitUserEvent>,
    woke: Cell<Instant>,
}

impl Reach {
    fn wake(&self) {
        self.woke.set(Instant::now());
        self.wake.send_event(WinitUserEvent::WakeUp).ok();
    }

    /// The mouse moved, or a button is up again.
    fn moved(&self) {
        self.aim();
        if NSEvent::pressedMouseButtons() != 0 || self.woke.get().elapsed() >= FRAME {
            self.wake();
        }
    }

    /// Has clicks reach what is under her where she is not solid. While a button is down its release
    /// goes where the press went, unless she is nowhere solid.
    fn aim(&self) {
        let solid = self.solid.borrow();
        if NSEvent::pressedMouseButtons() != 0 && !solid.is_empty() {
            return;
        }
        let (mouse, frame) = (NSEvent::mouseLocation(), self.window.frame());
        let from_top = frame.origin.y + frame.size.height - mouse.y;
        let at = DVec2::new(mouse.x - frame.origin.x, from_top).as_vec2();
        let hears = solid.iter().any(|solid| solid.contains(at));
        if self.window.ignoresMouseEvents() == hears {
            self.window.setIgnoresMouseEvents(!hears);
        }
    }
}

impl Drop for Panel {
    fn drop(&mut self) {
        for monitor in &self.monitors {
            // SAFETY: it is one that `NSEvent` gave.
            unsafe { NSEvent::removeMonitor(monitor) };
        }
        // Bevy closes a window a frame after it is gone, which may be a second, and until then it
        // would have the keys.
        WRITES.set(false);
        give_back(&self.reach.window, self.before.take());
        self.reach.window.orderOut(None);
        HERS.set(null());
    }
}

/// Makes her window a panel as soon as winit made it, and puts it in the corner.
fn appear(
    mut windows: Query<(Entity, &mut Window, &RawHandleWrapper), With<FoxWindow>>,
    proxy: Res<EventLoopProxyWrapper>,
    mut toy: NonSendMut<Toy>,
    mut commands: Commands,
) {
    let Ok((entity, mut window, handle)) = windows.single_mut() else {
        toy.0 = None;
        return;
    };
    if toy.0.is_some() {
        return;
    }
    let made = MainThreadMarker::new().zip(native(handle));
    let made = made.filter(|(_, native)| become_panel(native));
    let Some((first, native)) = made else {
        bevy_log::error!("macOS has no place for the fox");
        commands.entity(entity).remove::<RawHandleWrapper>();
        return;
    };
    corner(&native, first);
    native.orderFrontRegardless();
    window.visible = true;
    window.position = position(&native);
    let reach = Rc::new(Reach {
        window: native,
        solid: RefCell::default(),
        called: Cell::new(false),
        talk: RefCell::default(),
        wake: (**proxy).clone(),
        woke: Cell::new(Instant::now()),
    });
    toy.0 = Some(Panel {
        monitors: monitors(&reach),
        _talk: HotKey::press(TALK),
        _ear: Ear::new(&reach),
        reach,
        key: None,
        before: None,
    });
}

fn native(handle: &RawHandleWrapper) -> Option<Retained<NSWindow>> {
    let RawWindowHandle::AppKit(handle) = handle.get_window_handle() else {
        return None;
    };
    // SAFETY: the wrapper keeps winit's window, and so its view, and this is the first thread.
    let view = unsafe { handle.ns_view.cast::<NSView>().as_ref() };
    view.window()
}

/// Has her window behave as a panel that activates nothing; whether it does.
///
/// Winit makes ordinary windows. AppKit takes the style of such a panel from no other class than
/// `NSPanel`, and changing the class of a window that is observed ends Rig as it closes. So winit's
/// class answers for her window as a panel does.
fn become_panel(window: &NSWindow) -> bool {
    let Some(class) = AnyClass::get(c"WinitWindow") else {
        return false;
    };
    let Some(known) = class.instance_method(sel!(canBecomeKeyWindow)) else {
        return false;
    };
    let prevents = sel!(_setPreventsActivation:);
    if !class.responds_to(sel!(_isNonactivatingPanel)) || !class.responds_to(prevents) {
        return false;
    }
    HERS.set(std::ptr::from_ref(window).cast());
    let answers: [(Sel, extern "C-unwind" fn(&AnyObject, Sel) -> Bool); 3] = [
        (sel!(canBecomeKeyWindow), can_become_key),
        (sel!(canBecomeMainWindow), can_become_main),
        (sel!(_isNonactivatingPanel), activates_nothing),
    ];
    for (name, answer) in answers {
        // SAFETY: all three take nothing and give a `BOOL`, as `known` does, whose types they get.
        unsafe {
            let answer =
                std::mem::transmute::<extern "C-unwind" fn(&AnyObject, Sel) -> Bool, Imp>(answer);
            let class = std::ptr::from_ref(class).cast_mut();
            class_replaceMethod(class, name, answer, method_getTypeEncoding(known));
        }
    }
    // The window server is told this only as a panel is made, and else a click brings Rig to the
    // front, on macOS 15 and 26.
    // SAFETY: it takes a `BOOL` and gives nothing.
    let () = unsafe { msg_send![window, _setPreventsActivation: true] };
    window.makeFirstResponder(window.contentView().as_deref().map(|view| view.as_ref()));
    window.setLevel(LEVEL);
    window.setHidesOnDeactivate(false);
    window.setCanHide(false);
    window.setExcludedFromWindowsMenu(true);
    window.setIgnoresMouseEvents(true);
    window.setCollectionBehavior(
        NSWindowCollectionBehavior::CanJoinAllSpaces
            | NSWindowCollectionBehavior::Stationary
            | NSWindowCollectionBehavior::IgnoresCycle
            | NSWindowCollectionBehavior::FullScreenAuxiliary,
    );
    true
}

/// Puts her in the bottom right of the screen the person is at, above the Dock.
fn corner(window: &NSWindow, first: MainThreadMarker) {
    let Some(screen) = NSScreen::mainScreen(first) else {
        return;
    };
    let (free, size) = (screen.visibleFrame(), window.frame().size);
    // Her middle, which is that of her window, from there.
    let away = (MARGIN + SIDE / SCALE / 2) as f64;
    let place = NSPoint::new(
        free.origin.x + free.size.width - away - size.width / 2.0,
        free.origin.y + away - size.height / 2.0,
    );
    window.setFrameOrigin(place);
}

/// Points from the top left of the main screen for ones from its bottom left.
fn from_top(at: NSPoint) -> DVec2 {
    let main = CGDisplayBounds(CGMainDisplayID());
    DVec2::new(at.x, main.size.height - at.y)
}

fn position(window: &NSWindow) -> WindowPosition {
    let frame = window.frame();
    let top = NSPoint::new(frame.origin.x, frame.origin.y + frame.size.height);
    let at: IVec2 = (from_top(top) * window.backingScaleFactor())
        .round()
        .as_ivec2();
    WindowPosition::At(at)
}

/// Listens to the mouse, over other programs and over Rig. The system asks no permission for that,
/// and says nothing while the mouse is still.
fn monitors(reach: &Rc<Reach>) -> Vec<Retained<AnyObject>> {
    let mask = NSEventMask::MouseMoved
        | NSEventMask::LeftMouseDragged
        | NSEventMask::RightMouseDragged
        | NSEventMask::LeftMouseUp
        | NSEventMask::RightMouseUp;
    let ear = reach.clone();
    let theirs = RcBlock::new(move |_: NonNull<NSEvent>| ear.moved());
    let theirs = NSEvent::addGlobalMonitorForEventsMatchingMask_handler(mask, &theirs);
    let ear = reach.clone();
    let own = RcBlock::new(move |event: NonNull<NSEvent>| {
        ear.moved();
        event.as_ptr()
    });
    // SAFETY: the block gives back the event it was given.
    let own = unsafe { NSEvent::addLocalMonitorForEventsMatchingMask_handler(mask, &own) };
    theirs.into_iter().chain(own).collect()
}

/// Hands on where the mouse is, and that her key was pressed.
fn tell(
    toy: NonSend<Toy>,
    windows: Query<&Window, With<FoxWindow>>,
    mut mouse: ResMut<Mouse>,
    mut did: MessageWriter<Did>,
    mut keys: MessageWriter<TalkKey>,
) {
    let there = toy.0.as_ref().zip(windows.single().ok());
    mouse.set_if_neq(Mouse(there.map(|(_, window)| {
        from_top(NSEvent::mouseLocation()).as_vec2() * window.scale_factor()
    })));
    if let Some((panel, _)) = there {
        if panel.reach.called.take() {
            did.write(Did::Called);
        }
        keys.write_batch(panel.reach.talk.take());
    }
}

/// Does what the frame asks for.
fn obey(shown: Res<Shown>, solid: Query<&Solid, With<FoxWindow>>, mut toy: NonSendMut<Toy>) {
    let Some((panel, first)) = toy.0.as_mut().zip(MainThreadMarker::new()) else {
        return;
    };
    let solid = solid.single().map(|solid| solid.0.as_slice());
    let solid = solid.unwrap_or_default();
    if *panel.reach.solid.borrow() != solid {
        *panel.reach.solid.borrow_mut() = solid.to_vec();
    }
    // Her screen may be gone.
    let window = &panel.reach.window;
    if NSEvent::pressedMouseButtons() == 0 && !on_a_screen(window.frame(), first) {
        corner(window, first);
    }
    panel.reach.aim();
    if shown.0.hears != panel.key.is_some() {
        panel.key = shown.0.hears.then(|| HotKey::press(LINE));
    }
    let line = shown.0.line;
    if line == WRITES.replace(line) {
        return;
    }
    let app = NSApplication::sharedApplication(first);
    if line {
        panel.before = app.keyWindow();
        window.makeKeyWindow();
        tell_held(window);
    } else {
        give_back(window, panel.before.take());
    }
}

/// Has winit hear of each modifier that is down as she gets the keys, such as those of her own key: it
/// hears only of changes, and else says neither that they are down nor that they are up again.
fn tell_held(window: &NSWindow) {
    let Some(view) = window.contentView() else {
        return;
    };
    // Each key, its modifier, and the bit that says it is this one of the two.
    let keys = [
        (56, NSEventModifierFlags::Shift, 0x2),
        (60, NSEventModifierFlags::Shift, 0x4),
        (59, NSEventModifierFlags::Control, 0x1),
        (62, NSEventModifierFlags::Control, 0x2000),
        (58, NSEventModifierFlags::Option, 0x20),
        (61, NSEventModifierFlags::Option, 0x40),
        (55, NSEventModifierFlags::Command, 0x8),
        (54, NSEventModifierFlags::Command, 0x10),
    ];
    let mut flags = NSEventModifierFlags::empty();
    let session = CGEventSourceStateID::CombinedSessionState;
    let held = keys.into_iter();
    for (key, modifier, side) in held.filter(|key| CGEventSource::key_state(session, key.0)) {
        flags |= modifier | NSEventModifierFlags::from_bits_retain(side);
        let event = NSEvent::keyEventWithType_location_modifierFlags_timestamp_windowNumber_context_characters_charactersIgnoringModifiers_isARepeat_keyCode(
            NSEventType::FlagsChanged,
            NSPoint::ZERO,
            flags,
            0.0,
            window.windowNumber(),
            None,
            ns_string!(""),
            ns_string!(""),
            false,
            key,
        );
        if let Some(event) = event {
            view.flagsChanged(&event);
        }
    }
}

/// Gives the keys to Rig's own window `before`, or else to the program in front, which it was all
/// along: a panel gives them up only as it goes.
fn give_back(window: &NSWindow, before: Option<Retained<NSWindow>>) {
    if !window.isKeyWindow() {
        return;
    }
    if let Some(before) = before {
        return before.makeKeyWindow();
    }
    window.orderOut(None);
    window.orderFrontRegardless();
}

/// Whether the middle of `frame`, where she is, is on a screen.
fn on_a_screen(frame: NSRect, first: MainThreadMarker) -> bool {
    let middle = Vec2::new(frame.mid().x as f32, frame.mid().y as f32);
    NSScreen::screens(first).iter().any(|screen| {
        let NSRect { origin, size } = screen.frame();
        let [x, y, width, height] =
            [origin.x, origin.y, size.width, size.height].map(|side| side as f32);
        Rect::new(x, y, x + width, y + height).contains(middle)
    })
}

/// Control, Option and Command with a key, wherever the person is. The system tells only of this one,
/// and asks no permission.
struct HotKey(*mut c_void);

/// Hears of all her keys: Carbon takes a handler once.
struct Ear {
    handler: *mut c_void,
    /// What the handler is given.
    _reach: Rc<Reach>,
}

/// Carbon's name for a key: who asks, and a number.
#[repr(C)]
struct EventHotKeyId {
    signature: u32,
    id: u32,
}

/// Carbon's name for a kind of event.
#[repr(C)]
struct EventTypeSpec {
    class: u32,
    kind: u32,
}

#[link(name = "Carbon", kind = "framework")]
unsafe extern "C" {
    fn GetApplicationEventTarget() -> *mut c_void;
    fn InstallEventHandler(
        target: *mut c_void,
        handler: extern "C" fn(*mut c_void, *mut c_void, *mut c_void) -> i32,
        count: usize,
        kinds: *const EventTypeSpec,
        given: *mut c_void,
        made: *mut *mut c_void,
    ) -> i32;
    fn RemoveEventHandler(handler: *mut c_void) -> i32;
    fn RegisterEventHotKey(
        key: u32,
        modifiers: u32,
        id: EventHotKeyId,
        target: *mut c_void,
        options: u32,
        made: *mut *mut c_void,
    ) -> i32;
    fn UnregisterEventHotKey(key: *mut c_void) -> i32;
    fn GetEventKind(event: *mut c_void) -> u32;
    fn GetEventParameter(
        event: *mut c_void,
        name: u32,
        kind: u32,
        real_kind: *mut u32,
        size: usize,
        real_size: *mut usize,
        to: *mut c_void,
    ) -> i32;
}

/// The numbers of the keys, and where they are on a US keyboard.
const LINE: (u32, u32) = (33, 49);
const TALK: (u32, u32) = (34, 17);
/// What Carbon calls a key that went down, and one that is up again.
const DOWN: u32 = 5;
const UP: u32 = 6;
/// What Carbon takes for an event that is left to the next handler.
const NOT_HANDLED: i32 = -9874;

/// A key went down or up: `reach` is what [`Ear`] gave.
extern "C" fn pressed(_: *mut c_void, event: *mut c_void, reach: *mut c_void) -> i32 {
    let mut key = EventHotKeyId {
        signature: 0,
        id: 0,
    };
    let [name, kind] = [*b"----", *b"hkid"].map(u32::from_be_bytes);
    // SAFETY: the event is Carbon's, and has as its direct object a key's name, which fits in `key`.
    let (failed, up) = unsafe {
        let (size, to) = (size_of::<EventHotKeyId>(), (&raw mut key).cast());
        let failed = GetEventParameter(event, name, kind, null_mut(), size, null_mut(), to);
        (failed, GetEventKind(event) == UP)
    };
    // SAFETY: `Ear` keeps it until this handler is removed, and both are used on the first
    // thread alone.
    let Some(reach) = (unsafe { reach.cast::<Reach>().as_ref() }).filter(|_| failed == 0) else {
        return NOT_HANDLED;
    };
    let now = Instant::now();
    match (key.id, up) {
        // Up again, for its space not to repeat into the line.
        (id, true) if id == LINE.0 => reach.called.set(true),
        (id, true) if id == TALK.0 => reach.talk.borrow_mut().push(TalkKey::Up(now)),
        (id, false) if id == TALK.0 => reach.talk.borrow_mut().push(TalkKey::Down(now)),
        _ => return NOT_HANDLED,
    }
    reach.wake();
    0
}

impl Ear {
    fn new(reach: &Rc<Reach>) -> Self {
        let class = u32::from_be_bytes(*b"keyb");
        let kinds = [DOWN, UP].map(|kind| EventTypeSpec { class, kind });
        let given = Rc::as_ptr(reach).cast_mut().cast();
        let mut handler = null_mut();
        // SAFETY: as Carbon declares it, with a place to write to that outlives the call, and `given`
        // is kept until the handler is removed.
        let failed = unsafe {
            let target = GetApplicationEventTarget();
            InstallEventHandler(target, pressed, 2, kinds.as_ptr(), given, &mut handler)
        };
        if failed != 0 {
            bevy_log::warn!("macOS does not tell the fox of her keys ({failed})");
        }
        Self {
            handler,
            _reach: reach.clone(),
        }
    }
}

impl Drop for Ear {
    fn drop(&mut self) {
        if !self.handler.is_null() {
            // SAFETY: it is what Carbon gave, once.
            unsafe { RemoveEventHandler(self.handler) };
        }
    }
}

impl HotKey {
    /// Asks for the key. Where another program has it, a click on her still opens the line.
    fn press((id, place): (u32, u32)) -> Self {
        let name = EventHotKeyId {
            signature: u32::from_be_bytes(*b"RigF"),
            id,
        };
        let mut key = null_mut();
        // SAFETY: as Carbon declares it, with a place to write to that outlives the call.
        let failed = unsafe {
            RegisterEventHotKey(
                place,
                0x1900,
                name,
                GetApplicationEventTarget(),
                0,
                &mut key,
            )
        };
        if failed != 0 {
            bevy_log::warn!("macOS does not give the fox a key ({failed})");
        }
        Self(key)
    }
}

impl Drop for HotKey {
    fn drop(&mut self) {
        if !self.0.is_null() {
            // SAFETY: it is what Carbon gave, once.
            unsafe { UnregisterEventHotKey(self.0) };
        }
    }
}
