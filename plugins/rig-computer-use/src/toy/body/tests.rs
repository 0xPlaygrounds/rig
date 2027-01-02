//! She is laid out and touched as in Rig, without a window; and in CI drawn, into pictures.

use bevy::asset::{AssetApp, AssetPlugin};
use bevy::camera::visibility::VisibilityPlugin;
use bevy::camera::{CameraUpdateSystems, RenderTargetInfo};
use bevy::image::TextureAtlasLayout;
use bevy::input::keyboard::{Key, KeyCode, KeyboardInput};
use bevy::input::mouse::{MouseButton, MouseButtonInput};
use bevy::input::{ButtonState, InputPlugin};
use bevy::math::{IVec2, UVec2};
use bevy::mesh::MeshPlugin;
use bevy::prelude::{ComputedNode, MinimalPlugins, UiGlobalTransform};
use bevy::text::TextPlugin;
use bevy::time::TimeUpdateStrategy;
use bevy::ui::UiPlugin;
use bevy::window::{Ime, PrimaryWindow, WindowEvent, WindowResolution};

use rig_basics::orchestrator::CanTalk;
use rig_tui::crossterm::event::KeyCode as code;
use rig_tui::{InputAction, KeyBinding, KeyPress, KeyScope, RatatuiTerminal, TuiSurfacePlugin};

use super::*;
use crate::figure::Talk;
use crate::fox::Look;
use crate::fox::Mood;
use crate::toy::{CanCall, Did};

mod drawn;

/// A frame here.
const FRAME: Duration = Duration::from_millis(10);
/// The width of her screen.
const SCREEN: u32 = 1920;

fn look(mood: Mood) -> Look {
    Look {
        mood,
        talk: crate::figure::Talk::None,
        reached: true,
        hears: matches!(mood, Mood::Resting | Mood::Stopped),
        number: None,
        waits: false,
        line: false,
        said: None,
    }
}

fn line() -> Look {
    Look {
        line: true,
        ..look(Mood::Resting)
    }
}

fn said(said: impl Into<String>) -> Look {
    Look {
        said: Some(said.into()),
        ..look(Mood::Resting)
    }
}

/// What the person did to her.
#[derive(Resource, Default)]
struct Told(Vec<Did>);

/// Each time the talk key went down, as true, or up.
#[derive(Resource, Default)]
struct Talked(Vec<bool>);

/// Has her camera know the size of her window, as Bevy's renderer does.
fn know_size(windows: Query<&Window>, mut cameras: Query<(&mut Camera, &RenderTarget)>) {
    for (mut camera, target) in &mut cameras {
        if let RenderTarget::Window(WindowRef::Entity(window)) = target {
            let window = windows.get(*window).ok();
            camera.computed.target_info = window.map(|window| RenderTargetInfo {
                physical_size: window.resolution.physical_size(),
                scale_factor: window.scale_factor(),
            });
        }
    }
}

/// Her window as `face` makes it, on a screen.
fn her_window(world: &mut World, scale: f32, at: IVec2) -> Entity {
    let screen = Monitor {
        name: None,
        physical_height: 1080,
        physical_width: SCREEN,
        physical_position: IVec2::ZERO,
        refresh_rate_millihertz: None,
        scale_factor: f64::from(scale),
        video_modes: Vec::new(),
    };
    let screen = world.spawn(screen).id();
    let size = (Vec2::from(WINDOW) * scale).as_uvec2();
    let window = Window {
        resolution: WindowResolution::from(size).with_scale_factor_override(scale),
        position: WindowPosition::At(at),
        focused: false,
        ..Default::default()
    };
    world.spawn((FoxWindow, window, OnMonitor(screen))).id()
}

/// The keys of Rig's input that end a line, as Rig has them.
fn bind(world: &mut World) {
    for (key, action) in [
        (code::Enter, InputAction::Send),
        (code::Backspace, InputAction::Backspace),
    ] {
        let binding = KeyBinding::new(KeyPress::key(key), "").in_scope(KeyScope::Input);
        world.spawn((binding, action));
    }
}

/// Where she is in her window.
fn head() -> Rect {
    bounds(&Figure::new(Hers::default().0, 0.0))
}

struct Fox {
    app: App,
    window: Entity,
    rigs: Entity,
}

impl Fox {
    fn new(scale: f32) -> Self {
        let mut app = App::new();
        app.add_plugins((
            MinimalPlugins,
            AssetPlugin::default(),
            TextPlugin,
            InputPlugin,
            MeshPlugin,
            VisibilityPlugin,
            UiPlugin,
            TuiSurfacePlugin,
        ))
        // With the whole workspace UI picking may be on, and wants these.
        .init_resource::<bevy_picking::hover::HoverMap>()
        .init_resource::<bevy_picking::events::PointerState>()
        .add_message::<bevy_picking::pointer::PointerInput>()
        .add_message::<bevy_picking::backend::PointerHits>()
        .init_asset::<Image>()
        .init_asset::<TextureAtlasLayout>()
        .add_message::<Ime>()
        .add_message::<Did>()
        .insert_resource(TimeUpdateStrategy::ManualDuration(FRAME))
        .insert_resource(Shown(look(Mood::Resting)))
        .init_resource::<Told>()
        .init_resource::<Talked>()
        .add_systems(
            Update,
            (
                |mut did: MessageReader<Did>, mut told: ResMut<Told>| {
                    told.0.extend(did.read().cloned());
                },
                |mut keys: MessageReader<TalkKey>, mut talked: ResMut<Talked>| {
                    let downs = keys.read().map(|key| matches!(key, TalkKey::Down(_)));
                    talked.0.extend(downs);
                },
            )
                .in_set(ToySystems::Face),
        )
        .add_systems(PostUpdate, know_size.in_set(CameraUpdateSystems));
        add(&mut app);
        let rigs = app
            .world_mut()
            .spawn((Window::default(), PrimaryWindow))
            .id();
        bind(app.world_mut());
        app.update();
        let window = her_window(app.world_mut(), scale, IVec2::new(900, 900));
        let mut fox = Self { app, window, rigs };
        fox.frames(5);
        fox
    }

    fn frames(&mut self, frames: u32) {
        (0..frames).for_each(|_| self.app.update());
    }

    fn told(&mut self) -> Vec<Did> {
        std::mem::take(&mut self.app.world_mut().resource_mut::<Told>().0)
    }

    fn talked(&mut self) -> Vec<bool> {
        // A key of this frame may be read in the next.
        self.frames(1);
        std::mem::take(&mut self.app.world_mut().resource_mut::<Talked>().0)
    }

    fn show(&mut self, look: Look) {
        self.app.world_mut().resource_mut::<Shown>().0 = look;
        self.frames(1);
    }

    /// Has the system give her the keys, or take them.
    fn focus(&mut self, focused: bool) {
        if let Some(mut window) = self.app.world_mut().get_mut::<Window>(self.window) {
            window.focused = focused;
        }
        self.frames(1);
    }

    /// Opens the line, which has the keys a frame later.
    fn open(&mut self) {
        self.show(line());
        self.focus(true);
    }

    /// Has the mouse at this place in her window.
    fn goes(&mut self, at: Vec2) {
        if let Some(mut window) = self.app.world_mut().get_mut::<Window>(self.window) {
            window.set_cursor_position(Some(at));
        }
    }

    /// Where the small microphone is, if it is there.
    fn mark(&mut self) -> Option<Rect> {
        let mut lives = self.app.world_mut().query::<&Life>();
        lives.single(self.app.world()).ok()?.mark
    }

    fn button(&mut self, state: ButtonState) {
        let window = self.window;
        self.app.world_mut().write_message(MouseButtonInput {
            button: MouseButton::Left,
            state,
            window,
        });
        self.frames(1);
    }

    fn place(&self) -> Option<IVec2> {
        match self.app.world().get::<Window>(self.window)?.position {
            WindowPosition::At(at) => Some(at),
            _ => None,
        }
    }

    fn body<T>(&mut self, read: impl FnOnce(&World, &Body) -> T) -> Option<T> {
        let mut bodies = self.app.world_mut().query::<&Body>();
        let world = self.app.world();
        bodies.single(world).ok().map(|body| read(world, body))
    }

    /// Whether she is drawn in the frame that just was.
    fn is_drawn(&mut self) -> bool {
        self.body(|world, body| {
            world
                .get::<Camera>(body.camera)
                .is_some_and(|c| c.is_active)
        })
        .unwrap_or_default()
    }

    /// In how many of so many frames she is drawn.
    fn drawn_in(&mut self, frames: u32) -> usize {
        let drawn = (0..frames).filter(|_| {
            self.app.update();
            self.is_drawn()
        });
        drawn.count()
    }

    /// Whether she asks for the next frame at once, as she does while she moves.
    fn awake(&mut self) -> bool {
        let mut awake = self.app.world_mut().query::<&KeepAwake>();
        let mut awake = awake.iter(self.app.world());
        awake.any(|awake| awake.0 <= Duration::from_millis(250))
    }

    /// Whether she comes to rest within so many frames. A blink takes some of them.
    fn rests(&mut self, frames: u32) -> bool {
        (0..frames).any(|_| {
            self.app.update();
            !self.awake()
        })
    }

    fn key(&mut self, window: Entity, key: Key, code: KeyCode, state: ButtonState) {
        let text = match &key {
            Key::Character(text) => Some(text.clone()),
            Key::Space => Some(" ".into()),
            _ => None,
        };
        let input = KeyboardInput {
            key_code: code,
            logical_key: key,
            state,
            text: text.filter(|_| state == ButtonState::Pressed),
            repeat: false,
            window,
        };
        self.app.world_mut().write_message(WindowEvent::from(input));
    }

    fn types(&mut self, window: Entity, text: &str) {
        for c in text.chars() {
            let key = match c {
                ' ' => Key::Space,
                c => Key::Character(c.to_string().into()),
            };
            for state in [ButtonState::Pressed, ButtonState::Released] {
                self.key(window, key.clone(), KeyCode::KeyQ, state);
            }
        }
    }
}

#[test]
fn a_click_calls_her_and_a_drag_carries_her() {
    let on_her = head().center();
    for scale in [1.0, 1.5, 2.0] {
        let mut fox = Fox::new(scale);
        let start = fox.place().unwrap_or_default();
        let point = |fox: &mut Fox, by: Vec2| {
            let at = start.as_vec2() + (on_her + by) * scale;
            fox.app.world_mut().resource_mut::<Mouse>().0 = Some(at);
            fox.frames(1);
        };
        fox.goes(on_her);
        point(&mut fox, Vec2::ZERO);
        fox.button(ButtonState::Pressed);
        point(&mut fox, Vec2::new(2.0, 1.0));
        assert!(fox.told().is_empty(), "not before it is up");
        fox.button(ButtonState::Released);
        assert_eq!(fox.told(), [Did::Called]);
        assert_eq!(fox.place(), Some(start), "a hand is never quite still");

        point(&mut fox, Vec2::ZERO);
        fox.button(ButtonState::Pressed);
        for by in [Vec2::new(10.0, 0.0), Vec2::new(30.0, -8.0)] {
            point(&mut fox, by);
            let to = start.as_vec2() + by * scale;
            assert_eq!(fox.place(), Some(to.as_ivec2()));
        }
        fox.button(ButtonState::Released);
        assert!(fox.told().is_empty(), "a drag is no click");
        assert!(fox.awake(), "she wobbles");
        assert!(fox.rests(150), "and is still again");
    }
}

#[test]
fn held_still_she_is_the_talk_key_where_there_is_voice() {
    let mut fox = Fox::new(1.0);
    let start = fox.place().unwrap_or_default().as_vec2() + head().center();
    let holds = |fox: &mut Fox, by: Vec2| {
        fox.goes(head().center());
        fox.app.world_mut().resource_mut::<Mouse>().0 = Some(start);
        fox.button(ButtonState::Pressed);
        fox.app.world_mut().resource_mut::<Mouse>().0 = Some(start + by);
        fox.frames(1);
        std::thread::sleep(HOLD);
        fox.frames(1);
    };
    holds(&mut fox, Vec2::ZERO);
    fox.button(ButtonState::Released);
    assert!(fox.talked().is_empty(), "nothing listens");
    assert_eq!(fox.told(), [Did::Called]);

    fox.app.init_resource::<CanTalk>();
    holds(&mut fox, Vec2::new(3.0, 2.0));
    assert_eq!(fox.talked(), [true], "a finger is never quite still");
    fox.button(ButtonState::Released);
    assert_eq!(fox.talked(), [false]);
    assert!(fox.told().is_empty(), "it is no call");

    holds(&mut fox, Vec2::ZERO);
    fox.show(look(Mood::Acting));
    assert_eq!(fox.talked(), [true, false], "let go of when she is taken");
    fox.button(ButtonState::Released);
    fox.show(look(Mood::Resting));
    assert!(fox.talked().is_empty() && fox.told().is_empty());

    holds(&mut fox, Vec2::new(-30.0, 0.0));
    fox.button(ButtonState::Released);
    assert!(fox.talked().is_empty(), "she was carried");
}

#[test]
fn let_go_of_on_the_small_microphone_the_call_stays_open() {
    let mut fox = Fox::new(1.0);
    fox.app.init_resource::<CanTalk>();
    fox.app.init_resource::<CanCall>();
    let holds = |fox: &mut Fox| {
        fox.goes(head().center());
        fox.button(ButtonState::Pressed);
        assert_eq!(fox.mark(), None, "not before she is held for long");
        std::thread::sleep(HOLD);
        fox.frames(1);
        assert_eq!(fox.talked(), [true]);
        let mark = fox.mark();
        assert!(mark.is_some(), "it is there while she is held");
        mark.unwrap_or_default()
    };
    let mark = holds(&mut fox);
    assert!(mark.max.y < head().min.y, "above her");
    let solid = fox.app.world().get::<Solid>(fox.window);
    let solid = solid.is_some_and(|solid| solid.0.iter().any(|it| it.contains(mark.center())));
    assert!(solid, "the mouse is still hers there");
    fox.goes(mark.center());
    fox.button(ButtonState::Released);
    assert_eq!(fox.told(), [Did::Stays]);
    assert!(fox.talked().is_empty(), "the key is not up");
    assert_eq!(fox.mark(), None);

    // In the open call a press ends it, however long it is.
    fox.show(Look {
        talk: Talk::Open,
        hears: true,
        ..look(Mood::Listening)
    });
    fox.goes(head().center());
    fox.button(ButtonState::Pressed);
    std::thread::sleep(HOLD);
    fox.frames(2);
    assert_eq!(fox.mark(), None);
    fox.button(ButtonState::Released);
    assert_eq!(fox.told(), [Did::Called]);
    assert!(fox.talked().is_empty());

    // Let go of anywhere else, or nowhere, the microphone closes.
    fox.show(look(Mood::Resting));
    for at in [Some(mark.center() - Vec2::new(60.0, 0.0)), None] {
        holds(&mut fox);
        fox.goes(mark.center());
        fox.frames(1);
        if let Some(mut window) = fox.app.world_mut().get_mut::<Window>(fox.window) {
            window.set_cursor_position(at);
        }
        fox.button(ButtonState::Released);
        assert_eq!(fox.talked(), [false]);
        assert!(fox.told().is_empty());
    }
}

#[test]
fn the_small_microphone_keeps_clear_of_the_edges() {
    let (her, size) = (head(), Vec2::new(960.0, 540.0));
    let middle = her.center();
    for at in [
        Vec2::new(20.0, 20.0),
        Vec2::new(940.0, 20.0),
        Vec2::new(20.0, 520.0),
        Vec2::new(940.0, 520.0),
        Vec2::new(480.0, 270.0),
    ] {
        let corner = at - middle;
        let mark = mark::place(her, Some((corner, size)));
        let on_screen = Rect::from_corners(mark.min + corner, mark.max + corner);
        let all = Rect::from_corners(Vec2::ZERO, size).inflate(-10.0);
        assert!(
            all.contains(on_screen.min) && all.contains(on_screen.max),
            "{at}: {on_screen:?}"
        );
        assert!(mark.intersect(her).is_empty(), "not on her");
    }
}

#[test]
fn a_finger_that_turns_back_again_and_again_pets_her() {
    let mut fox = Fox::new(1.0);
    let start = fox.place().unwrap_or_default();
    let on_her = start.as_vec2() + head().center();
    fox.goes(head().center());
    fox.app.world_mut().resource_mut::<Mouse>().0 = Some(on_her);
    fox.button(ButtonState::Pressed);
    for by in [12.0, 24.0, 8.0, -4.0, 12.0, 24.0, 8.0, -4.0, 12.0, 24.0] {
        fox.app.world_mut().resource_mut::<Mouse>().0 = Some(on_her + Vec2::new(by, 0.0));
        fox.frames(1);
    }
    assert_eq!(fox.place(), Some(start), "she is where she was");
    fox.button(ButtonState::Released);
    assert!(fox.told().is_empty());
}

#[test]
fn nobody_calls_her_while_an_agent_works_or_beside_her() {
    let mut fox = Fox::new(1.0);
    let solid = |fox: &Fox| {
        let solid = fox.app.world().get::<Solid>(fox.window);
        solid.map(|solid| solid.0.clone()).unwrap_or_default()
    };
    assert_eq!(solid(&fox), [head()]);
    fox.goes(her().center() - Vec2::new(448.0, 0.0));
    fox.button(ButtonState::Pressed);
    fox.button(ButtonState::Released);
    fox.show(look(Mood::Acting));
    assert!(solid(&fox).is_empty(), "clicks go through her");
    fox.goes(head().center());
    fox.button(ButtonState::Pressed);
    fox.button(ButtonState::Released);
    assert!(fox.told().is_empty());
    fox.show(line());
    let both = solid(&fox);
    assert_eq!(both.len(), 2);
    assert!(
        both.iter()
            .any(|solid| solid.contains(her().center() - Vec2::new(168.0, 0.0)))
    );
}

/// What is typed until then goes to the window before, and nobody should think it comes here.
#[test]
fn a_line_is_seen_once_the_keys_are_hers() {
    let mut fox = Fox::new(1.0);
    let seen = |fox: &mut Fox| {
        let display = fox.body(|world, body| world.get::<Node>(body.board).map(|it| it.display));
        display.flatten() == Some(Display::Flex)
    };
    fox.show(line());
    fox.frames(5);
    assert!(!seen(&mut fox), "not before she has them");
    fox.focus(true);
    assert!(seen(&mut fox));
    // It stays although they are taken for a moment.
    fox.focus(false);
    assert!(seen(&mut fox));
    fox.show(look(Mood::Resting));
    assert!(!seen(&mut fox));

    // An answer stays until the line takes its place, and a desktop that says nothing gets one too.
    fox.show(said("An answer."));
    assert!(seen(&mut fox));
    fox.show(line());
    assert!(seen(&mut fox));
    fox.show(look(Mood::Resting));
    fox.show(line());
    fox.frames(20);
    assert!(!seen(&mut fox) && fox.awake());
    fox.frames(25);
    assert!(seen(&mut fox));
}

#[test]
fn a_line_is_written_when_the_key_that_ends_it_is_up() {
    let mut fox = Fox::new(1.0);
    let hers = fox.window;
    for (key, code, wrote) in [
        (Key::Enter, KeyCode::Enter, Some("ça, Zoë".to_owned())),
        (Key::Escape, KeyCode::Escape, None),
    ] {
        fox.open();
        fox.types(hers, "ça, Zoë");
        // All in one frame, as a slow one has it.
        fox.key(hers, key.clone(), code, ButtonState::Pressed);
        fox.frames(3);
        assert!(fox.told().is_empty(), "the key is still down");
        fox.key(hers, key, code, ButtonState::Released);
        fox.frames(1);
        assert_eq!(fox.told(), [Did::Wrote(wrote)]);
        fox.show(look(Mood::Resting));
    }
}

#[test]
fn a_key_of_another_window_does_nothing_to_the_line() {
    let mut fox = Fox::new(1.0);
    let (hers, rigs) = (fox.window, fox.rigs);
    fox.open();
    fox.types(rigs, "rm");
    fox.types(hers, "hi");
    fox.types(rigs, "x");
    for state in [ButtonState::Pressed, ButtonState::Released] {
        fox.key(rigs, Key::Enter, KeyCode::Enter, state);
    }
    fox.frames(1);
    assert!(fox.told().is_empty());
    for state in [ButtonState::Pressed, ButtonState::Released] {
        fox.key(hers, Key::Enter, KeyCode::Enter, state);
    }
    fox.frames(1);
    assert_eq!(fox.told(), [Did::Wrote(Some("hi".to_owned()))]);
}

#[test]
fn a_line_ends_when_the_keys_go_before_its_last_one_is_up() {
    let mut fox = Fox::new(1.0);
    let hers = fox.window;
    fox.open();
    fox.types(hers, "hi");
    fox.key(hers, Key::Enter, KeyCode::Enter, ButtonState::Pressed);
    fox.frames(1);
    assert!(fox.told().is_empty());
    fox.focus(false);
    assert_eq!(fox.told(), [Did::Wrote(Some("hi".to_owned()))]);
}

#[test]
fn a_line_left_for_another_window_ends_as_with_escape() {
    let mut fox = Fox::new(1.0);
    let hers = fox.window;
    fox.show(line());
    fox.frames(5);
    assert!(fox.told().is_empty(), "the keys are still to come");
    fox.focus(true);
    fox.types(hers, "hi");
    fox.frames(5);
    assert!(fox.told().is_empty());
    fox.focus(false);
    fox.frames(5);
    assert_eq!(fox.told(), [Did::Wrote(None)], "once");

    // The next one is as new.
    fox.show(look(Mood::Resting));
    fox.show(line());
    fox.frames(5);
    assert!(fox.told().is_empty());
}

/// The desktop takes its time to take the keys back after a line, and tells so when
/// the next one is open already.
#[test]
fn a_line_opened_right_after_another_stays_open() {
    let mut fox = Fox::new(1.0);
    let hers = fox.window;
    fox.open();
    fox.types(hers, "one");
    for state in [ButtonState::Pressed, ButtonState::Released] {
        fox.key(hers, Key::Enter, KeyCode::Enter, state);
    }
    fox.frames(1);
    assert_eq!(fox.told(), [Did::Wrote(Some("one".to_owned()))]);
    fox.show(look(Mood::Resting));
    fox.show(line());
    fox.focus(false);
    fox.frames(3);
    assert!(fox.told().is_empty(), "that was the end of the one before");
    fox.focus(true);
    fox.types(hers, "two");
    for state in [ButtonState::Pressed, ButtonState::Released] {
        fox.key(hers, Key::Enter, KeyCode::Enter, state);
    }
    fox.frames(1);
    assert_eq!(fox.told(), [Did::Wrote(Some("two".to_owned()))]);

    // If the keys don't come back, the person went on elsewhere after all.
    fox.show(look(Mood::Resting));
    fox.show(line());
    fox.focus(false);
    fox.frames(200);
    assert_eq!(fox.told(), [Did::Wrote(None)]);
}

#[test]
fn she_is_drawn_only_when_there_is_something_new() {
    let mut fox = Fox::new(2.0);
    assert_eq!(fox.drawn_in(100), 0, "at rest");
    assert!(fox.rests(50), "nor does she ask for a frame");
    // Until after her first blink: her eyes shut, and open.
    assert_eq!(fox.drawn_in(350), 2, "a blink");
    fox.frames(100);
    fox.open();
    fox.show(look(Mood::Resting));
    fox.show(line());
    assert!(fox.is_drawn());
    fox.frames(3);
    assert!(fox.drawn_in(100) <= 2, "an open line, and a blink");
    let hers = fox.window;
    fox.types(hers, "a");
    fox.frames(1);
    assert!(fox.is_drawn(), "typed");
    fox.show(said("Done.".to_owned()));
    assert!(fox.is_drawn());
    fox.frames(3);
    assert!(fox.drawn_in(50) <= 2, "an answer, and a blink");
    fox.show(look(Mood::Acting));
    assert!(fox.is_drawn() && fox.awake());
    fox.frames(3);
    let nods = fox.drawn_in(100);
    assert!((3..=7).contains(&nods), "{nods} in a second");
    fox.show(look(Mood::Stopped));
    assert!(fox.rests(150));
}

#[test]
fn all_of_her_goes_with_her_window() {
    let mut fox = Fox::new(1.0);
    fox.show(line());
    fox.app.world_mut().despawn(fox.window);
    fox.frames(2);
    let mut left = fox
        .app
        .world_mut()
        .query_filtered::<Entity, Or<(With<Camera>, With<bevy::prelude::Node>)>>();
    assert_eq!(left.iter(fox.app.world()).count(), 0);
}

#[test]
fn the_line_is_where_there_is_room() {
    let wide = SCREEN as f32;
    assert_eq!(
        side(wide - 24.0, wide, head()),
        (false, WIDEST),
        "lower right"
    );
    assert_eq!(
        side(wide / 2.0, wide, head()),
        (false, WIDEST),
        "in the middle"
    );
    assert_eq!(side(24.0, wide, head()), (true, WIDEST), "lower left");
    assert_eq!(side(300.0, wide, head()), (true, WIDEST));
    assert_eq!(
        side(-10.0, wide, head()),
        (true, WIDEST),
        "half off the screen"
    );
    let (right, room) = side(316.0, 600.0, head());
    assert!(
        !right && room == 316.0 - (WINDOW[0] / 2.0 - head().min.x) - GAP,
        "a small screen: {room}"
    );

    for (scale, x, right) in [(1.0, 1400, false), (1.0, -440, true), (2.0, -880, true)] {
        let mut fox = Fox::new(scale);
        let window = fox.window;
        if let Some(mut window) = fox.app.world_mut().get_mut::<Window>(window) {
            window.position = WindowPosition::At(IVec2::new(x, 0));
        }
        fox.open();
        let of_line = fox.body(|world, body| {
            let node = world.get::<ComputedNode>(body.board)?;
            let at = world.get::<UiGlobalTransform>(body.board)?.translation;
            Some((at.x / scale, node.size().x / scale))
        });
        let (middle, wide) = of_line.flatten().unwrap_or_default();
        assert_eq!(wide, f32::from(columns(WIDEST)) * CELL + 2.0 * PAD);
        let beside = if right {
            head().max.x + GAP + wide / 2.0
        } else {
            head().min.x - GAP - wide / 2.0
        };
        assert!((middle - beside).abs() < 0.51, "{middle} {beside}");
    }
}

#[test]
fn an_answer_is_drawn_whole_as_far_as_there_is_room() {
    let text = |lines: Vec<rig_tui::ratatui::text::Line>| -> Vec<String> {
        lines.iter().map(ToString::to_string).collect()
    };
    let answer = "**Two** things:\n\n- one\n- two";
    let all = text(beside::written(answer, 60, 15));
    assert!(all.concat().contains("Two things:"), "{all:?}");
    assert!(all.len() >= 4, "{all:?}");
    let some = text(beside::written(answer, 60, 2));
    assert_eq!(
        some,
        [all.first().cloned().unwrap_or_default(), "…".to_owned()]
    );

    assert!(rows(1052.0, 1080.0).0, "up from the bottom");
    assert!(!rows(28.0, 1080.0).0, "down from the top");
    assert_eq!(rows(28.0, 56.0).1, 1, "a tiny screen");

    let mut fox = Fox::new(1.0);
    let size = |fox: &mut Fox| {
        let mut grids = fox.app.world_mut().query::<&RatatuiTerminal>();
        let grid = grids.iter(fox.app.world()).next();
        grid.map(|grid| (grid.grid().size().width, grid.grid().size().height))
    };
    fox.show(said("Done."));
    assert_eq!(size(&mut fox), Some((5, 1)));
    fox.show(said("狐 says ".repeat(400)));
    let (wide, high) = size(&mut fox).unwrap_or_default();
    assert!(
        wide <= columns(WIDEST) && (10..=20).contains(&high),
        "{wide}x{high}"
    );
    // The line is level with her, and the answer stays above it.
    fox.show(Look {
        line: true,
        ..said("Done.")
    });
    fox.focus(true);
    assert_eq!(size(&mut fox), Some((columns(WIDEST), 2)));
}

#[test]
fn she_looks_at_the_mouse() {
    assert_eq!(towards(Vec2::new(5.0, 5.0)), [0, 0]);
    assert_eq!(towards(Vec2::new(-900.0, 20.0)), [-1, 0]);
    assert_eq!(towards(Vec2::new(300.0, -300.0)), [1, -1]);
}

#[test]
fn another_fox_comes_for_another_session() {
    let mut fox = Fox::new(1.0);
    let kit = rig_ink::Line::default().of("a session").genome();
    fox.app.insert_resource(Hers(kit.clone()));
    fox.frames(70);
    let says = fox.app.world().resource::<Mused>().0.clone();
    assert_eq!(says, Some(kit.name.clone()));
    let at = fox.app.world().get::<Solid>(fox.window).cloned();
    let hers = bounds(&Figure::new(kit, 0.0));
    assert_eq!(at, Some(Solid(vec![hers])), "a hand finds her where she is");
    fox.frames(400);
    assert_eq!(fox.app.world().resource::<Mused>().0, None);
}
