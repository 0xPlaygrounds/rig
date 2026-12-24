//! The last pass: from Bevy's linear picture to what a Wayland compositor
//! blends. Takes the place of Bevy's upscaling blit, and only touches the
//! part of the screen something was painted on, which is usually a few percent.

use bevy::asset::embedded_asset;
use bevy::core_pipeline::upscaling::upscaling;
use bevy::core_pipeline::{Core2d, Core2dSystems, FullscreenShader};
use bevy::ecs::schedule::ScheduleCleanupPolicy;
use bevy::prelude::*;
use bevy::render::extract_component::{ExtractComponent, ExtractComponentPlugin};
use bevy::render::render_resource::binding_types::texture_2d;
use bevy::render::render_resource::{
    BindGroup, BindGroupEntries, BindGroupLayoutDescriptor, BindGroupLayoutEntries,
    CachedRenderPipelineId, ColorTargetState, ColorWrites, FragmentState, PipelineCache,
    RenderPassDescriptor, RenderPipelineDescriptor, ShaderStages, TextureFormat, TextureSampleType,
    TextureViewId,
};
use bevy::render::renderer::{RenderContext, ViewQuery};
use bevy::render::view::ViewTarget;
use bevy::render::{Render, RenderApp, RenderStartup, RenderSystems};

/// Goes on the camera: the box, in physical pixels, that has any paint in it.
#[derive(Component, ExtractComponent, Clone, Copy, Default, PartialEq, Debug)]
#[extract_app(RenderApp)]
pub struct Painted {
    pub min: UVec2,
    pub size: UVec2,
}

pub struct ComposePlugin;

impl Plugin for ComposePlugin {
    fn build(&self, app: &mut App) {
        embedded_asset!(app, "shaders/compose.wesl");
        app.add_plugins(ExtractComponentPlugin::<Painted>::default());
        let Some(render) = app.get_sub_app_mut(RenderApp) else { return };
        render
            .add_systems(RenderStartup, init)
            .add_systems(Render, specialize.in_set(RenderSystems::Prepare));
        let removed = render.world_mut().schedule_scope(Core2d, |world, core| {
            core.add_systems(compose.after(Core2dSystems::PostProcess));
            core.remove_systems_in_set(upscaling, world, ScheduleCleanupPolicy::RemoveSystemsOnly)
        });
        assert!(removed.is_ok_and(|n| n == 1), "Bevy's upscaling pass is not where it was");
    }
}

#[derive(Resource)]
struct Compose {
    layout: BindGroupLayoutDescriptor,
    descriptor: RenderPipelineDescriptor,
    pipeline: Option<(TextureFormat, CachedRenderPipelineId)>,
}

fn init(mut commands: Commands, assets: Res<AssetServer>, triangle: Res<FullscreenShader>) {
    let layout = BindGroupLayoutDescriptor::new(
        "compose_layout",
        &BindGroupLayoutEntries::single(
            ShaderStages::FRAGMENT,
            texture_2d(TextureSampleType::Float { filterable: false }),
        ),
    );
    let descriptor = RenderPipelineDescriptor {
        label: Some("compose_pipeline".into()),
        layout: vec![layout.clone()],
        vertex: triangle.to_vertex_state(),
        fragment: Some(FragmentState {
            shader: assets.load("embedded://rig_companion_hud/shaders/compose.wesl"),
            ..default()
        }),
        ..default()
    };
    commands.insert_resource(Compose { layout, descriptor, pipeline: None });
}

fn specialize(
    mut state: ResMut<Compose>,
    cache: Res<PipelineCache>,
    views: Query<&ViewTarget, With<Painted>>,
) {
    let Some(format) = views.iter().find_map(ViewTarget::out_texture_view_format) else { return };
    if state.pipeline.is_some_and(|(f, _)| f == format) {
        return;
    }
    let mut descriptor = state.descriptor.clone();
    if let Some(fragment) = &mut descriptor.fragment {
        fragment.targets =
            vec![Some(ColorTargetState { format, blend: None, write_mask: ColorWrites::ALL })];
    }
    state.pipeline = Some((format, cache.queue_render_pipeline(descriptor)));
}

fn compose(
    view: ViewQuery<(&ViewTarget, &Painted)>,
    state: Res<Compose>,
    cache: Res<PipelineCache>,
    mut bound: Local<Option<(TextureViewId, BindGroup)>>,
    mut ctx: RenderContext,
) {
    let (target, painted) = view.into_inner();
    let source = target.main_texture_view();
    if bound.as_ref().is_none_or(|(id, _)| *id != source.id()) {
        let group = ctx.render_device().create_bind_group(
            "compose_bind_group",
            &cache.get_bind_group_layout(&state.layout),
            &BindGroupEntries::single(source),
        );
        *bound = Some((source.id(), group));
    }
    let Some(out) = target.out_texture_color_attachment(Some(LinearRgba::NONE)) else { return };
    // Begun even with nothing to draw: the clear is what empties the screen.
    let mut pass = ctx.command_encoder().begin_render_pass(&RenderPassDescriptor {
        label: Some("compose"),
        color_attachments: &[Some(out)],
        ..default()
    });
    let pipeline = state.pipeline.and_then(|(_, id)| cache.get_render_pipeline(id));
    let full = target.main_texture().size();
    let min = painted.min.min(UVec2::new(full.width, full.height));
    let size = painted.size.min(UVec2::new(full.width, full.height) - min);
    if let (Some(pipeline), Some((_, group))) = (pipeline, &*bound)
        && size.min_element() > 0
    {
        pass.set_scissor_rect(min.x, min.y, size.x, size.y);
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, group, &[]);
        pass.draw(0..3, 0..1);
    }
}
