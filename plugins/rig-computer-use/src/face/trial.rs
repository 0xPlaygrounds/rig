//! A door for the random schedules of the companion: the fox without a window
//! or a desktop. What she does with what was written and heard is as ever.

use super::*;

/// The fox, drawn nowhere. All of [`add`](super::add) but what makes her window.
pub fn add(app: &mut App) {
    let mut face = Face::new(Host::own());
    face.fox = Some(Fox::new(Wake::new(|| {})));
    let look = face.look();
    app.insert_resource(face)
        .insert_resource(Shown(look))
        .init_resource::<Companion>()
        .add_message::<Did>()
        .add_observer(said_elsewhere)
        .add_observer(say_answer)
        .add_systems(
            Update,
            (
                turn,
                be_told,
                hand_on,
                say_partner,
                say_questions,
                say_who,
                show,
            )
                .chain(),
        );
    app.world_mut().spawn((Surface::default(), FoxWindow));
}

/// A tap on her. What is in front of the person is not asked of a desktop.
pub fn tap(world: &mut World) {
    let file = std::env::current_exe().and_then(File::open).ok();
    let mut face = world.resource_mut::<Face>();
    if face.line.is_none() && face.pinning.is_none() {
        let pool = IoTaskPool::get();
        face.pinning = file.map(|file| pool.spawn(async move { Some((None, file)) }));
    }
}

/// The line ends, with what was written or as with Escape.
pub fn wrote(world: &mut World, text: Option<String>) {
    world.write_message(Did::Wrote(text));
}

/// Whether her window has the keys.
pub fn focus(world: &mut World, focused: bool) {
    let mut windows = world.query_filtered::<&mut Surface, With<FoxWindow>>();
    for mut window in windows.iter_mut(world) {
        window.focused = focused;
    }
}

/// What a person sees of her.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Seen {
    /// The line is open.
    pub line: bool,
    /// What is written beside her.
    pub said: Option<String>,
    /// She shows that the person is heard.
    pub listens: bool,
    /// Something written is not handed on yet.
    pub sending: bool,
}

pub fn seen(world: &World) -> Seen {
    let look = &world.resource::<Shown>().0;
    let face = world.resource::<Face>();
    Seen {
        line: look.line,
        said: look.said.clone(),
        listens: look.mood == Mood::Listening,
        sending: face.sending.is_some() || face.pinning.is_some(),
    }
}
