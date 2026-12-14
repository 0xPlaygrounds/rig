use bevy_app::{App, TaskPoolPlugin};
use bevy_asset::AssetPlugin;
use bevy_ecs::{prelude::*, template::EntityTemplate};
use bevy_scene::{ScenePlugin, prelude::*};

#[derive(Component, Clone, Default)]
struct Source(Input);

#[derive(Component, FromTemplate)]
struct Review(String, Entity);

fn review(role: &str, source: EntityTemplate) -> impl Scene {
    bsn! { Review(role, source) }
}

fn plan() -> Result<Vec<Branch>, Box<dyn std::error::Error>> {
    let mut app = App::new();
    app.add_plugins((
        TaskPoolPlugin::default(),
        AssetPlugin::default(),
        ScenePlugin,
    ));
    let world = app.world_mut();
    world.spawn_scene_list(bsn_list! {
        #Shared Source(Input::Shared)
        --
        #Blind Source(Input::Blind)
        --
        @review("left", #Shared)
        --
        @review("right", #Shared)
    })?;

    let mut branches = Vec::new();
    for Review(role, source) in world.query::<&Review>().iter(world) {
        let input = world
            .get::<Source>(*source)
            .ok_or_else(|| format!("{role}: expected a source"))?;
        branches.push(Branch::new(role, input.0));
    }
    Ok(branches)
}
