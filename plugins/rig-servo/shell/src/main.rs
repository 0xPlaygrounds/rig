//! The window of rig-servo. It shows the interface the plugin names, passes
//! what the page and Rig say to each other through, and keeps the page in
//! the window until the next one works. It knows no agents and has no
//! authority: what a page asks for is checked in Rig.
//!
//! `rig-servo-shell` is started by the plugin and reads its stdin.
//! `rig-servo-shell --rehearse DIR` tries the interface in `DIR` and exits.

mod engine;
mod keys;
mod rehearsal;
#[path = "../../src/wire.rs"]
mod wire;

use std::error::Error;
use std::io::{BufRead, Write};
use std::path::PathBuf;
use std::process::ExitCode;
use std::rc::Rc;
use std::time::{Duration, Instant};

use euclid::Scale;
use serde_json::Value;
use servo::{
    CompositionEvent, CompositionState, DevicePoint, EventLoopWaker, ImeEvent, InputEvent,
    MouseButton, MouseButtonAction, MouseButtonEvent, MouseLeftViewportEvent, MouseMoveEvent,
    RenderingContext, WheelDelta, WheelEvent, WheelMode, WindowRenderingContext,
};
use winit::application::ApplicationHandler;
use winit::dpi::LogicalSize;
use winit::event::{ElementState, Ime, MouseButton as WinitButton, MouseScrollDelta, WindowEvent};
use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoop, EventLoopProxy};
use winit::keyboard::ModifiersState;
use winit::raw_window_handle::{HasDisplayHandle, HasWindowHandle};
use winit::window::{Window, WindowId};

use engine::{Engine, Event, Page};
use wire::{FromShell, ToShell};

/// How long a page has to get ready, and to take what it is told.
const PATIENCE: Duration = Duration::from_secs(10);
/// A little over the time Servo leaves between two frames.
const FRAME: Duration = Duration::from_millis(20);
/// How far a notch of the wheel goes, as in Servo's own browser.
const NOTCH: f32 = 76.0;

fn main() -> ExitCode {
    let mut args = std::env::args_os().skip(1);
    if args.next().is_some_and(|arg| arg == "--rehearse") {
        let dir = PathBuf::from(args.next().unwrap_or_default());
        let why = rehearsal::rehearse(dir).err();
        let passed = why.is_none();
        say(&FromShell::Rehearsed { why });
        // Servo's threads may be stuck in the page's script.
        std::process::exit(i32::from(!passed));
    }
    match window() {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("rig-servo-shell: {error}");
            ExitCode::FAILURE
        }
    }
}

/// Tells the plugin `what`. It is gone when nobody reads it, and stdin ends
/// then too.
fn say(what: &FromShell) {
    trace("say", what);
    if let Ok(mut line) = serde_json::to_vec(what) {
        line.push(b'\n');
        let mut out = std::io::stdout().lock();
        out.write_all(&line).and_then(|()| out.flush()).ok();
    }
}

/// For the benchmark: when what was said, with `RIG_SERVO_TRACE` set.
fn trace(way: &str, what: &impl std::fmt::Debug) {
    if std::env::var_os("RIG_SERVO_TRACE").is_some() {
        let now = std::time::SystemTime::now();
        let at = now
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap_or_default();
        let what: String = format!("{what:?}").chars().take(120).collect();
        eprintln!("trace {:.4} {way} {what}", at.as_secs_f64());
    }
}

enum Wake {
    Servo,
    Rig(ToShell),
    /// Rig ended.
    Gone,
}

#[derive(Clone)]
struct Waker(EventLoopProxy<Wake>);

impl EventLoopWaker for Waker {
    fn clone_box(&self) -> Box<dyn EventLoopWaker> {
        Box::new(self.clone())
    }

    fn wake(&self) {
        self.0.send_event(Wake::Servo).ok();
    }
}

fn window() -> Result<(), Box<dyn Error>> {
    let events = EventLoop::<Wake>::with_user_event().build()?;
    let proxy = events.create_proxy();
    std::thread::Builder::new()
        .name("rig".to_owned())
        .spawn(move || {
            for line in std::io::stdin().lock().lines() {
                let Ok(line) = line else { break };
                match serde_json::from_str(&line) {
                    Ok(told) => {
                        proxy.send_event(Wake::Rig(told)).ok();
                    }
                    Err(error) => eprintln!("rig-servo-shell: {error}"),
                }
            }
            proxy.send_event(Wake::Gone).ok();
        })?;
    let mut shell = Shell {
        waker: Waker(events.create_proxy()),
        early: Vec::new(),
        open: None,
        failed: None,
    };
    events.run_app(&mut shell)?;
    match shell.failed {
        Some(error) => Err(error),
        // Not a return: Servo's threads may be stuck in a page's script.
        None => std::process::exit(0),
    }
}

struct Shell {
    waker: Waker,
    /// What Rig said before there was a window.
    early: Vec<ToShell>,
    open: Option<Open>,
    failed: Option<Box<dyn Error>>,
}

/// The window and its pages.
struct Open {
    engine: Engine,
    context: Rc<WindowRenderingContext>,
    window: Window,
    /// The page in the window.
    shown: Option<Watched>,
    /// The page that takes the window once it works.
    next: Option<Watched>,
    /// When to ask Servo again whether there is more to paint.
    again: Option<Instant>,
    held: ModifiersState,
    mouse: DevicePoint,
}

struct Watched {
    page: Page,
    /// When it has to have answered.
    due: Option<Instant>,
    /// The error it reported.
    fault: Option<String>,
}

impl ApplicationHandler<Wake> for Shell {
    fn resumed(&mut self, events: &ActiveEventLoop) {
        if self.open.is_some() {
            return;
        }
        match Open::new(events, &self.waker) {
            Ok(mut open) => {
                for told in self.early.drain(..) {
                    open.told(told);
                }
                self.open = Some(open);
            }
            Err(error) => {
                self.failed = Some(error);
                events.exit();
            }
        }
    }

    fn user_event(&mut self, events: &ActiveEventLoop, wake: Wake) {
        match (wake, &mut self.open) {
            (Wake::Gone, _) => events.exit(),
            (Wake::Rig(told), Some(open)) => open.told(told),
            (Wake::Rig(told), None) => self.early.push(told),
            (Wake::Servo, _) => {}
        }
    }

    fn window_event(&mut self, events: &ActiveEventLoop, _: WindowId, event: WindowEvent) {
        if let WindowEvent::CloseRequested = event {
            say(&FromShell::Closed);
            events.exit();
        } else if let Some(open) = &mut self.open {
            open.input(event);
        }
    }

    fn about_to_wait(&mut self, events: &ActiveEventLoop) {
        let Some(open) = &mut self.open else {
            return;
        };
        open.turn();
        let pages = [&open.shown, &open.next].into_iter().flatten();
        let due = pages.filter_map(|page| page.due).chain(open.again);
        events.set_control_flow(match due.min() {
            Some(due) => ControlFlow::WaitUntil(due),
            None => ControlFlow::Wait,
        });
    }
}

impl Open {
    fn new(events: &ActiveEventLoop, waker: &Waker) -> Result<Self, Box<dyn Error>> {
        let look = Window::default_attributes()
            .with_title("rig")
            .with_inner_size(LogicalSize::new(1280, 720));
        let window = events.create_window(look)?;
        window.set_ime_allowed(true);
        let context = WindowRenderingContext::new(
            events.display_handle()?,
            window.window_handle()?,
            window.inner_size(),
        );
        let context = Rc::new(context.map_err(|error| format!("no OpenGL: {error:?}"))?);
        context
            .make_current()
            .map_err(|error| format!("no OpenGL: {error:?}"))?;
        Ok(Self {
            engine: Engine::new(context.clone(), waker.clone_box()),
            context,
            window,
            shown: None,
            next: None,
            again: None,
            held: ModifiersState::empty(),
            mouse: DevicePoint::zero(),
        })
    }

    fn told(&mut self, told: ToShell) {
        trace("told", &told);
        match told {
            ToShell::Show { version, dir } => {
                let scale = self.window.scale_factor() as f32;
                self.next = self.engine.open(version, dir, scale).map(|page| Watched {
                    page,
                    due: Some(Instant::now() + PATIENCE),
                    fault: None,
                });
                // With nothing in the window, there is nothing to keep there.
                if let (None, Some(next)) = (&self.shown, &self.next) {
                    next.page.view.show();
                }
            }
            ToShell::Page { version, messages } => {
                let pages = [&mut self.shown, &mut self.next].into_iter().flatten();
                for watched in pages.filter(|watched| watched.page.version == version) {
                    watched.page.give(&messages);
                    watched.due = Some(Instant::now() + PATIENCE);
                }
            }
        }
    }

    /// Lets Servo work and passes on what happened.
    fn turn(&mut self) {
        for (version, event) in self.engine.turn() {
            if self.is_next(version) {
                self.starting(version, event);
            } else if self
                .shown
                .as_ref()
                .is_some_and(|it| it.page.version == version)
            {
                self.running(version, event);
            }
        }
        let now = Instant::now();
        self.again = self.again.filter(|again| *again > now);
        let late = |page: &Option<Watched>| {
            let page = page.as_ref()?;
            page.due
                .is_some_and(|due| due <= now)
                .then_some(page.page.version)
        };
        if let Some(version) = late(&self.next) {
            let fault = self.next.as_mut().and_then(|next| next.fault.take());
            let stuck = fault.is_none();
            let why = fault.unwrap_or_else(|| "It did not get ready in time".to_owned());
            self.fail(version, why, stuck);
        }
        if let Some(version) = late(&self.shown) {
            let why = "It stopped answering".to_owned();
            self.fail(version, why, true);
        }
        if self.engine.painted() {
            self.window.request_redraw();
        }
    }

    fn is_next(&self, version: u64) -> bool {
        self.next
            .as_ref()
            .is_some_and(|it| it.page.version == version)
    }

    /// Drops the page that was to take the window, or leaves the one that
    /// has it for the plugin to replace.
    fn fail(&mut self, version: u64, why: String, stuck: bool) {
        if self.is_next(version) {
            self.next = None;
        } else if let Some(shown) = &mut self.shown {
            shown.due = None;
        }
        say(&FromShell::Failed {
            version,
            why,
            stuck,
        });
    }

    /// Something happened to the page that is to take the window.
    fn starting(&mut self, version: u64, event: Event) {
        match event {
            Event::Said(said) => match name(&said) {
                "ready" => say(&FromShell::Ready { version }),
                "error" => {
                    if let Some(next) = &mut self.next {
                        next.fault.get_or_insert_with(|| why(&said));
                        // The rest of it may still say more.
                        next.due = Some(Instant::now() + Duration::from_millis(300));
                    }
                }
                _ => {}
            },
            Event::Took(Ok(())) => {
                self.shown = self.next.take();
                if let Some(shown) = &mut self.shown {
                    shown.due = None;
                    shown.page.view.show();
                    shown.page.view.set_focused(true);
                    let mouse = MouseMoveEvent::new(self.mouse.into());
                    let mouse = InputEvent::MouseMove(mouse);
                    shown.page.view.notify_input_event(mouse);
                }
                say(&FromShell::Shown { version });
                say(&FromShell::Took { version });
            }
            Event::Took(Err(why)) => self.fail(version, why, false),
            Event::Crashed(why) => self.fail(version, format!("Servo crashed: {why}"), false),
        }
    }

    /// Something happened to the page in the window.
    fn running(&mut self, version: u64, event: Event) {
        match event {
            Event::Said(said) => match name(&said) {
                "ready" => {}
                "error" => say(&FromShell::Fault {
                    version,
                    why: why(&said),
                }),
                _ => say(&FromShell::Page {
                    version,
                    action: said,
                }),
            },
            Event::Took(Ok(())) => {
                if let Some(shown) = &mut self.shown {
                    shown.due = None;
                }
                say(&FromShell::Took { version });
            }
            Event::Took(Err(why)) => self.fail(version, why, false),
            Event::Crashed(why) => self.fail(version, format!("Servo crashed: {why}"), false),
        }
    }

    /// Paints the pages that are not hidden, which any page of the window does.
    fn paint(&mut self) {
        let Some(any) = self.shown.as_ref().or(self.next.as_ref()) else {
            return;
        };
        trace("paint", &any.page.version);
        any.page.view.paint();
        if std::env::var_os("RIG_SERVO_TRACE").is_some() {
            use servo::{DeviceIntPoint, DeviceIntRect, DeviceIntSize};
            let all = DeviceIntRect::from_origin_and_size(
                DeviceIntPoint::zero(),
                DeviceIntSize::new(1280, 720),
            );
            let picture = self.context.read_to_image(all);
            let light = picture.map(|picture| picture.pixels().filter(|it| it.0[0] > 150).count());
            trace("light pixels", &light);
        }
        self.window.pre_present_notify();
        self.context.present();
        // A frame that is ready within a frame's time of this one is held
        // back, and nothing says when that is over.
        self.again = Some(Instant::now() + FRAME);
    }

    fn input(&mut self, event: WindowEvent) {
        // Kept without a page too: the next one starts from them.
        match &event {
            WindowEvent::ModifiersChanged(held) => self.held = held.state(),
            WindowEvent::CursorMoved { position, .. } => {
                self.mouse = DevicePoint::new(position.x as f32, position.y as f32);
            }
            _ => {}
        }
        if let WindowEvent::RedrawRequested = event {
            return self.paint();
        }
        let Some(view) = self.shown.as_ref().map(|shown| &shown.page.view) else {
            return;
        };
        let send = |event| {
            view.notify_input_event(event);
        };
        match event {
            WindowEvent::Resized(size) if size.width > 0 && size.height > 0 => view.resize(size),
            WindowEvent::ScaleFactorChanged { scale_factor, .. } => {
                view.set_hidpi_scale_factor(Scale::new(scale_factor as f32));
            }
            WindowEvent::Focused(focused) => view.set_focused(focused),
            WindowEvent::KeyboardInput { event, .. } => {
                send(InputEvent::Keyboard(keys::event(&event, self.held)));
            }
            WindowEvent::Ime(ime) => compose(ime, send),
            WindowEvent::CursorMoved { .. } => {
                send(InputEvent::MouseMove(MouseMoveEvent::new(
                    self.mouse.into(),
                )));
            }
            WindowEvent::CursorLeft { .. } => {
                send(InputEvent::MouseLeftViewport(
                    MouseLeftViewportEvent::default(),
                ));
            }
            WindowEvent::MouseInput { state, button, .. } => {
                let action = match state {
                    ElementState::Pressed => MouseButtonAction::Down,
                    ElementState::Released => MouseButtonAction::Up,
                };
                let button = match button {
                    WinitButton::Left => MouseButton::Primary,
                    WinitButton::Middle => MouseButton::Auxiliary,
                    WinitButton::Right => MouseButton::Secondary,
                    _ => return,
                };
                let click = MouseButtonEvent::new(action, button, self.mouse.into());
                send(InputEvent::MouseButton(click));
            }
            WindowEvent::MouseWheel { delta, .. } => {
                let (x, y) = match delta {
                    MouseScrollDelta::LineDelta(x, y) => {
                        (f64::from(x * NOTCH), f64::from(y * NOTCH))
                    }
                    MouseScrollDelta::PixelDelta(delta) => (delta.x, delta.y),
                };
                let mode = WheelMode::DeltaPixel;
                let delta = WheelDelta { x, y, z: 0.0, mode };
                let held = keys::modifiers(self.held);
                send(InputEvent::Wheel(WheelEvent::new(
                    delta,
                    self.mouse.into(),
                    held,
                )));
            }
            _ => {}
        }
    }
}

fn compose(ime: Ime, send: impl Fn(InputEvent)) {
    let say = |state, data: String| {
        let event = CompositionEvent { state, data };
        send(InputEvent::Ime(ImeEvent::Composition(event)));
    };
    match ime {
        Ime::Enabled => {}
        Ime::Preedit(text, _) => say(CompositionState::Update, text),
        Ime::Commit(text) => send(InputEvent::Ime(ImeEvent::Commit(text))),
        Ime::Disabled => {}
    }
}

fn name(said: &Value) -> &str {
    said.get("t").and_then(Value::as_str).unwrap_or_default()
}

fn why(said: &Value) -> String {
    let why = said.get("why").and_then(Value::as_str);
    why.unwrap_or("An error").to_owned()
}
