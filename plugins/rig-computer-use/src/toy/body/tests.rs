//! She is laid out and touched as in Rig, without a window; and in CI drawn, into pictures.

use bevy::asset::{AssetApp, AssetPlugin};
use bevy::camera::visibility::VisibilityPlugin;
use bevy::camera::{CameraUpdateSystems, RenderTargetInfo};
use bevy::image::TextureAtlasLayout;
use bevy::input::InputPlugin;
use bevy::input::keyboard::{Key, KeyCode, KeyboardInput};
use bevy::input_focus::{FocusedInput, InputDispatchPlugin, InputFocusPlugin};
use bevy::math::UVec2;
use bevy::mesh::MeshPlugin;
use bevy::prelude::MinimalPlugins;
use bevy::text::TextPlugin;
use bevy::time::TimeUpdateStrategy;
use bevy::ui::UiPlugin;
use bevy::window::{Ime, PrimaryWindow, WindowResolution};

use super::*;
use crate::fox::{Look, picture};

mod drawn;

/// A frame here.
const FRAME: Duration = Duration::from_millis(10);
/// The width of her screen.
const SCREEN: u32 = 1920;

fn look(mood: Mood, beside: Beside) -> Look {
    Look {
        mood,
        hears: matches!(mood, Mood::Resting | Mood::Stopped),
        number: None,
        beside,
    }
}

/// What she did, all of it, and which of Rig's keys Rig's own window got.
#[derive(Resource, Default)]
struct Told(Vec<Did>, Vec<Entity>);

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
        ..Default::default()
    };
    world.spawn((FoxWindow, window, OnMonitor(screen))).id()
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
            InputFocusPlugin,
            InputDispatchPlugin,
            MeshPlugin,
            VisibilityPlugin,
            UiPlugin,
        ))
        // With the whole workspace UI picking may be on, and wants these.
        .init_resource::<bevy_picking::hover::HoverMap>()
        .init_resource::<bevy_picking::events::PointerState>()
        .add_message::<bevy_picking::pointer::PointerInput>()
        .add_message::<bevy_picking::backend::PointerHits>()
        .init_asset::<Image>()
        .init_asset::<TextureAtlasLayout>()
        .add_message::<CursorMoved>()
        .add_message::<Ime>()
        .add_message::<Did>()
        .insert_resource(TimeUpdateStrategy::ManualDuration(FRAME))
        .insert_resource(Shown(look(Mood::Resting, Beside::Nothing)))
        .init_resource::<Told>()
        .add_systems(
            Update,
            |mut did: MessageReader<Did>, mut told: ResMut<Told>| {
                told.0.extend(did.read().cloned());
            },
        )
        .add_systems(PostUpdate, know_size.in_set(CameraUpdateSystems));
        add(&mut app);
        let rigs = app
            .world_mut()
            .spawn((Window::default(), PrimaryWindow))
            .observe(
                |key: On<FocusedInput<KeyboardInput>>, mut told: ResMut<Told>| {
                    told.1.push(key.input.window);
                },
            )
            .id();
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

    fn show(&mut self, look: Look) {
        self.app.world_mut().resource_mut::<Shown>().0 = look;
        self.frames(1);
    }

    fn goes(&mut self, position: Vec2) {
        let window = self.window;
        self.app.world_mut().write_message(CursorMoved {
            window,
            position,
            delta: None,
        });
        self.frames(1);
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

    fn awake(&mut self) -> bool {
        let mut awake = self.app.world_mut().query::<&KeepAwake>();
        awake.iter(self.app.world()).next().is_some()
    }

    fn key(&mut self, window: Entity, key: Key, code: KeyCode, state: ButtonState) {
        let text = match &key {
            Key::Character(text) => Some(text.clone()),
            Key::Space => Some(" ".into()),
            _ => None,
        };
        self.app.world_mut().write_message(KeyboardInput {
            key_code: code,
            logical_key: key,
            state,
            text: text.filter(|_| state == ButtonState::Pressed),
            repeat: false,
            window,
        });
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
    for (scale, mouse) in [(1.0, false), (2.0, false), (1.5, true)] {
        let mut fox = Fox::new(scale);
        let start = fox.place().unwrap_or_default();
        let point = |fox: &mut Fox, by: Vec2| {
            if mouse {
                let at = start.as_vec2() + (on_her + by) * scale;
                fox.app.world_mut().resource_mut::<Mouse>().0 = Some(at);
                fox.frames(1);
            } else {
                // Where it is in her window, which goes with it.
                let gone = fox.place().unwrap_or_default() - start;
                fox.goes(on_her + by - gone.as_vec2() / scale);
            }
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
        fox.frames(60);
        assert!(!fox.awake(), "and is still again");
    }
}

#[test]
fn nobody_calls_her_while_an_agent_works_or_beside_her() {
    let mut fox = Fox::new(1.0);
    let solid = |fox: &Fox| {
        let solid = fox.app.world().get::<Solid>(fox.window);
        solid.map(|solid| solid.0.clone()).unwrap_or_default()
    };
    assert_eq!(solid(&fox), [head()]);
    fox.goes(Vec2::new(20.0, 28.0));
    fox.button(ButtonState::Pressed);
    fox.button(ButtonState::Released);
    fox.show(look(Mood::Acting, Beside::Nothing));
    assert!(solid(&fox).is_empty(), "clicks go through her");
    fox.goes(head().center());
    fox.button(ButtonState::Pressed);
    fox.button(ButtonState::Released);
    assert!(fox.told().is_empty());
    fox.show(look(Mood::Resting, Beside::Line));
    let both = solid(&fox);
    assert_eq!(both.len(), 2);
    assert!(
        both.iter()
            .any(|solid| solid.contains(Vec2::new(300.0, 28.0)))
    );
}

#[test]
fn a_line_is_written_when_the_key_that_ends_it_is_up() {
    let mut fox = Fox::new(1.0);
    let hers = fox.window;
    for (key, code, wrote) in [
        (Key::Enter, KeyCode::Enter, Some("ça, Zoë".to_owned())),
        (Key::Escape, KeyCode::Escape, None),
    ] {
        fox.show(look(Mood::Resting, Beside::Line));
        fox.types(hers, "ça, Zoë");
        // All in one frame, as a slow one has it.
        fox.key(hers, key.clone(), code, ButtonState::Pressed);
        fox.frames(3);
        assert!(fox.told().is_empty(), "the key is still down");
        fox.key(hers, key, code, ButtonState::Released);
        fox.frames(1);
        assert_eq!(fox.told(), [Did::Wrote(wrote)]);
        fox.show(look(Mood::Resting, Beside::Nothing));
    }
}

#[test]
fn keys_go_to_the_window_they_were_typed_in() {
    let mut fox = Fox::new(1.0);
    let (hers, rigs) = (fox.window, fox.rigs);
    let got = |fox: &mut Fox| {
        let got = std::mem::take(&mut fox.app.world_mut().resource_mut::<Told>().1);
        got.into_iter().filter(|window| *window == hers).count()
    };
    let focus = |fox: &Fox| fox.app.world().resource::<InputFocus>().get();
    let before = focus(&fox);
    fox.show(look(Mood::Resting, Beside::Line));
    assert_ne!(focus(&fox), before);
    fox.types(rigs, "rm");
    fox.types(hers, "hi");
    fox.types(rigs, "x");
    fox.key(rigs, Key::Enter, KeyCode::Enter, ButtonState::Pressed);
    fox.key(rigs, Key::Enter, KeyCode::Enter, ButtonState::Released);
    fox.frames(1);
    assert_eq!(fox.app.world().resource::<Told>().1.len(), 8, "Rig's");
    assert_eq!(got(&mut fox), 0, "and none of hers");
    assert!(fox.told().is_empty(), "nor was the line ended");
    fox.key(hers, Key::Enter, KeyCode::Enter, ButtonState::Pressed);
    fox.key(hers, Key::Enter, KeyCode::Enter, ButtonState::Released);
    fox.frames(1);
    assert_eq!(fox.told(), [Did::Wrote(Some("hi".to_owned()))]);
    fox.show(look(Mood::Resting, Beside::Nothing));
    assert_eq!(focus(&fox), before, "given back");
}

#[test]
fn an_input_method_keeps_its_keys() {
    let mut fox = Fox::new(1.0);
    let window = fox.window;
    fox.show(look(Mood::Resting, Beside::Line));
    let compose = |fox: &mut Fox, value: &str| {
        fox.app.world_mut().write_message(Ime::Preedit {
            window,
            value: value.to_owned(),
            cursor: None,
        });
    };
    let enter = |fox: &mut Fox| {
        for state in [ButtonState::Pressed, ButtonState::Released] {
            fox.key(window, Key::Enter, KeyCode::Enter, state);
            fox.frames(1);
        }
    };
    compose(&mut fox, "きつ");
    enter(&mut fox);
    assert!(fox.told().is_empty());
    compose(&mut fox, "");
    fox.app.world_mut().write_message(Ime::Commit {
        window,
        value: "狐".to_owned(),
    });
    fox.frames(1);
    enter(&mut fox);
    assert_eq!(fox.told(), [Did::Wrote(Some("狐".to_owned()))]);
}

#[test]
fn she_is_drawn_only_when_there_is_something_new() {
    let mut fox = Fox::new(2.0);
    assert_eq!(fox.drawn_in(100), 0, "at rest");
    assert!(!fox.awake(), "nor does she ask for a frame");
    // Until after her first blink: her eyes shut, and open.
    assert_eq!(fox.drawn_in(400), 2, "a blink");
    fox.show(look(Mood::Resting, Beside::Line));
    assert!(fox.is_drawn());
    fox.frames(3);
    assert_eq!(fox.drawn_in(100), 0, "an open line");
    let hers = fox.window;
    fox.types(hers, "a");
    fox.frames(1);
    assert!(fox.is_drawn(), "typed");
    fox.show(look(Mood::Resting, Beside::Said("Done.".to_owned())));
    assert!(fox.is_drawn());
    fox.frames(3);
    assert_eq!(fox.drawn_in(50), 0, "an answer");
    fox.show(look(Mood::Acting, Beside::Nothing));
    assert!(fox.is_drawn() && fox.awake());
    fox.frames(3);
    let nods = fox.drawn_in(100);
    assert!((3..=5).contains(&nods), "{nods} in a second");
    fox.show(look(Mood::Stopped, Beside::Nothing));
    fox.frames(3);
    assert!(!fox.awake());
}

#[test]
fn all_of_her_goes_with_her_window() {
    let mut fox = Fox::new(1.0);
    let before = fox.app.world().resource::<InputFocus>().get();
    fox.show(look(Mood::Resting, Beside::Line));
    fox.app.world_mut().despawn(fox.window);
    fox.frames(2);
    let mut left = fox
        .app
        .world_mut()
        .query_filtered::<Entity, Or<(With<Camera>, With<bevy::prelude::Node>)>>();
    assert_eq!(left.iter(fox.app.world()).count(), 0);
    assert_eq!(fox.app.world().resource::<InputFocus>().get(), before);
}

#[test]
fn the_line_is_where_there_is_room() {
    let wide = SCREEN as f32;
    assert_eq!(side(wide - 40.0, wide), (false, WIDEST), "lower right");
    assert_eq!(side(wide / 2.0, wide), (false, WIDEST), "in the middle");
    assert_eq!(side(8.0, wide), (true, WIDEST), "lower left");
    assert_eq!(side(300.0, wide), (true, WIDEST));
    assert_eq!(side(-10.0, wide), (true, WIDEST), "half off the screen");
    let (right, room) = side(300.0, 600.0);
    assert!(!right && room == 296.0, "a small screen: {room}");

    for (scale, x, right) in [(1.0, 1400, false), (1.0, -440, true), (2.0, -880, true)] {
        let mut fox = Fox::new(scale);
        let window = fox.window;
        if let Some(mut window) = fox.app.world_mut().get_mut::<Window>(window) {
            window.position = WindowPosition::At(IVec2::new(x, 0));
        }
        fox.show(look(Mood::Resting, Beside::Line));
        let of_line = fox.body(|world, body| {
            let node = world.get::<ComputedNode>(body.line)?;
            let at = world.get::<UiGlobalTransform>(body.line)?.translation;
            Some((at.x / scale, node.size().x / scale))
        });
        let (middle, wide) = of_line.flatten().unwrap_or_default();
        assert_eq!(wide, WIDEST);
        let beside = head().width() / 2.0 + GAP + WIDEST / 2.0;
        let beside = if right { beside } else { -beside };
        assert_eq!(middle, WINDOW[0] / 2.0 + beside);
    }
}

#[test]
fn a_long_answer_is_cut_between_characters() {
    let wide = |text: &str| text.chars().count() as f32;
    assert_eq!(said::cut("Fertig, Zoë", 11.0, wide), "Fertig, Zoë");
    assert_eq!(said::cut("Fertig, Zoë", 10.0, wide), "Fertig, Z…");
    assert_eq!(said::cut("Fertig, Zoë", 9.0, wide), "Fertig,…");
    assert_eq!(said::cut("狐狐狐", 2.0, wide), "狐…");
    assert_eq!(said::cut("狐狐狐", 0.0, wide), "");

    let mut fox = Fox::new(1.0);
    fox.show(look(Mood::Resting, Beside::Said("狐 says ".repeat(40))));
    let said = fox.body(|world, body| {
        let text = world.get::<Text>(body.words).map(|text| text.0.clone());
        let sizes = [body.said, body.words].map(|node| world.get::<ComputedNode>(node));
        (
            text,
            sizes.map(|node| node.map_or(0.0, |node| node.size().x)),
        )
    });
    let (text, [board, words]) = said.unwrap_or_default();
    assert!(text.is_some_and(|text| text.ends_with('…') && text.len() < 200));
    assert!(board <= WIDEST && words <= WIDEST - 2.0 * PAD && words > 300.0);
}

#[test]
fn she_looks_at_the_mouse_and_moves_with_her_mood() {
    assert_eq!(towards(Vec2::new(5.0, 5.0)), IVec2::ZERO);
    assert_eq!(towards(Vec2::new(-900.0, 20.0)), IVec2::new(-1, 0));
    assert_eq!(towards(Vec2::new(300.0, -300.0)), IVec2::new(1, -1));
    for mood in Mood::ALL {
        let (_, every) = pose(mood, Duration::ZERO);
        let poses = (0..100).map(|i| pose(mood, FRAME * 20 * i).0);
        let mut poses: Vec<Pose> = poses.collect();
        poses.dedup();
        assert_eq!(poses.len() > 1, every.is_some(), "{mood:?}");
    }
}

#[test]
fn her_parts_make_up_her_head() {
    let [wide, high] = DOTS;
    let corner = |dots: usize| (SIDE - dots * 4) / 2;
    for mood in Mood::ALL {
        let whole = picture(mood);
        let parts = [Part::Ears, Part::Face, Part::Eyes(mood)].map(part);
        for (x, y) in (0..high).flat_map(|y| (0..wide).map(move |x| (x, y))) {
            let at = (y * wide + x) * 4;
            let over = parts.iter().rev().filter_map(|part| part.get(at..at + 4));
            let ours = over.into_iter().find(|pixel| pixel.last() == Some(&255));
            let at = (corner(high) + y * 4) * SIDE + corner(wide) + x * 4;
            let theirs = whole.get(at * 4..at * 4 + 4);
            let theirs = theirs.filter(|pixel| pixel.last() == Some(&255));
            let flipped = theirs.map(|pixel| pixel.iter().take(3).rev().copied().collect());
            let ours: Option<Vec<u8>> = ours.map(|pixel| pixel.iter().take(3).copied().collect());
            assert_eq!(ours, flipped, "{mood:?} at {x}, {y}");
        }
    }
}
