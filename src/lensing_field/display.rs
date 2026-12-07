// Full-screen lensing display pass.
//
// Distorts the lit scene by the GPU-simulated deflection field as a
// post-process over the camera's `ViewTarget`, instead of sampling an
// offscreen scene capture onto a world-space quad. Running after the scene
// (and any lighting composited into the view) means the lens warps the final
// lit pixels at full screen resolution.
//
// Per screen pixel: reconstruct the world position from the camera's inverse
// view-projection, sample the deflection field at that world position, project
// the deflected world position back to screen space, and read the lit scene
// there. The per-lens photon-ring and event-horizon discs are drawn on top in
// world space, matching the field's source lenses.
//
// Backdrop lenses (`BackdropLens`) are drawn by the same shader, built with
// `BACKDROP`, before the 2D opaque pass: the transparent layers at or behind
// the backdrop cut are drawn and warped by the backdrop lenses' own `Lens`
// shapes, then the opaque and alpha-masked items and the transparent layers in
// front are drawn over them unbent. This plugin replaces Bevy's
// `main_transparent_pass_2d` with one that skips the items already drawn; with
// no backdrop lens in view it draws the phase whole, as Bevy's does.

use std::ops::Range;

use bevy::core_pipeline::core_2d::{Transparent2d, main_opaque_pass_2d, main_transparent_pass_2d};
use bevy::core_pipeline::{Core2d, Core2dSystems, FullscreenShader};
use bevy::ecs::schedule::ScheduleCleanupPolicy;
use bevy::ecs::system::SystemParam;
use bevy::prelude::*;
use bevy::render::camera::ExtractedCamera;
use bevy::render::diagnostic::RecordDiagnostics;
use bevy::render::extract_component::ExtractComponentPlugin;
use bevy::render::render_asset::RenderAssets;
use bevy::render::render_phase::{PhaseItem, SortedRenderPhase, ViewSortedRenderPhases};
use bevy::render::render_resource::StoreOp;
use bevy::render::render_resource::binding_types::{
    sampler, texture_2d, texture_3d, uniform_buffer,
};
use bevy::render::render_resource::{
    BindGroupEntries, BindGroupLayoutDescriptor, BindGroupLayoutEntries, BlendState,
    CachedPipelineState, CachedRenderPipelineId, ColorTargetState, ColorWrites, FilterMode,
    FragmentState, MultisampleState, Operations, PipelineCache, PrimitiveState,
    RenderPassColorAttachment, RenderPassDescriptor, RenderPipeline, RenderPipelineDescriptor,
    Sampler, SamplerBindingType, SamplerDescriptor, ShaderStages, ShaderType,
    SpecializedRenderPipeline, SpecializedRenderPipelines, TextureFormat, TextureSampleType,
    UniformBuffer,
};
use bevy::render::renderer::{RenderContext, RenderDevice, RenderQueue, ViewQuery};
use bevy::render::texture::GpuImage;
use bevy::render::view::{ExtractedView, ViewDepthTexture, ViewTarget};
use bevy::render::{Render, RenderApp, RenderSystems};
use bevy::shader::Shader;
use msg_post_process::PostProcessAppExt;

use crate::lensing_field::extract::{ExtractedLensingField, MAX_BACKDROP_SOURCES};
use crate::lensing_field::sources::DeflectionSource;
use crate::{ColorQuantizeUniforms, DiscData, LensData, LensingHoleCamera, MAX_DISCS, MAX_LENSES};

const DISPLAY_SHADER: &str = "embedded://msg_shaders/shaders/lensing_display.wgsl";

/// Per-frame uniform for the display fragment shader.
///
/// Carries the camera transforms (to map between screen and world) plus the
/// gathered lens array and canvas geometry the field was simulated over.
#[derive(Clone, ShaderType)]
struct LensingDisplayUniform {
    /// Maps world space to clip space; used to project a deflected world
    /// position back onto the screen.
    clip_from_world: Mat4,
    /// Inverse of `clip_from_world`; reconstructs the world position of a
    /// screen pixel.
    world_from_clip: Mat4,
    /// `xy` = canvas world-space center, `zw` = canvas world-space extent. The
    /// field is sampled in this canvas's UV space.
    canvas_center_extent: Vec4,
    /// Camera viewport within the render target, normalized by target size.
    /// `xy` = viewport origin / target size, `zw` = viewport size / target size.
    /// `(0, 0, 1, 1)` when no viewport is set (full-target render).
    viewport_rect: Vec4,
    /// Mirrored guard band for off-screen deflected samples. `xy` = band width
    /// per axis in full-target UV (screen pixels normalized by target size),
    /// `z` = mirror enable (`1.0` on, `0.0` off), `w` unused.
    edge_mirror: Vec4,
    /// Linear-RGBA fallback color blended in beyond the mirrored guard band.
    /// The alpha scales the blend at full overshoot.
    edge_fallback_color: Vec4,
    /// Palette quantization applied only to the photon-ring / shadow-edge band.
    /// `palette_size == 0` disables it.
    quantization: ColorQuantizeUniforms,
    /// Number of populated entries in `lenses`.
    count: u32,
    /// Physical pixels per art pixel, rounded from the camera projection.
    /// Passed as a uniform so the pixel grid keeps a fixed screen-space block
    /// size even when the projection shifts mid-animation.
    art_pixel_scale: f32,
    /// Number of populated entries in `discs`.
    disc_count: u32,
    lenses: [LensData; MAX_LENSES],
    /// Accretion discs, drawn over the warp.
    discs: [DiscData; MAX_DISCS],
    /// `Lens` sources the backdrop pass bends by in place of the field; unused
    /// by the scene pass.
    backdrop_sources: [DeflectionSource; MAX_BACKDROP_SOURCES],
    /// Number of populated entries in `backdrop_sources`.
    backdrop_source_count: u32,
    /// Falloff exponent shared by every `Lens` source.
    lens_falloff: f32,
    /// Multiplier on the field's injected force, applied to the backdrop bend
    /// so a backdrop lens bends as far as the same lens in the field.
    force_scale: f32,
    /// The render target's size in physical pixels, for snapping to its
    /// art-pixel grid.
    target_size: Vec2,
}

impl Default for LensingDisplayUniform {
    fn default() -> Self {
        Self {
            clip_from_world: Mat4::IDENTITY,
            world_from_clip: Mat4::IDENTITY,
            canvas_center_extent: Vec4::new(0.0, 0.0, 1.0, 1.0),
            viewport_rect: Vec4::new(0.0, 0.0, 1.0, 1.0),
            edge_mirror: Vec4::ZERO,
            edge_fallback_color: Vec4::ZERO,
            quantization: ColorQuantizeUniforms::default(),
            count: 0,
            art_pixel_scale: 4.0,
            disc_count: 0,
            lenses: [LensData::default(); MAX_LENSES],
            discs: [DiscData::default(); MAX_DISCS],
            backdrop_sources: [DeflectionSource::default(); MAX_BACKDROP_SOURCES],
            backdrop_source_count: 0,
            lens_falloff: 1.0,
            force_scale: 1.0,
            target_size: Vec2::ONE,
        }
    }
}

/// The camera mapping one frame's display passes share.
struct DisplayView {
    clip_from_world: Mat4,
    viewport_rect: Vec4,
    edge_mirror: Vec4,
    art_pixel_scale: f32,
    /// The render target's size in physical pixels.
    target_size: Option<UVec2>,
}

impl DisplayView {
    /// The target's pixels, in physical pixels from its top-left corner, that
    /// any of `discs` can cover: the scissor of their pass, one art pixel wider
    /// than their bounds since a disc is snapped to art-pixel cells. `None` when
    /// no disc reaches the target.
    fn disc_scissor(&self, discs: &[DiscData]) -> Option<URect> {
        let target = self.target_size?.as_vec2();
        let mut bounds = Rect::EMPTY;
        for disc in discs {
            let center = disc.center_rotation_bound.truncate().truncate();
            let reach = disc.center_rotation_bound.w;
            for corner in [
                Vec2::NEG_ONE,
                Vec2::new(1.0, -1.0),
                Vec2::new(-1.0, 1.0),
                Vec2::ONE,
            ] {
                let clip = self.clip_from_world * (center + corner * reach).extend(0.0).extend(1.0);
                let ndc = clip.truncate().truncate() / clip.w;
                let viewport_uv = Vec2::new(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
                let uv = self.viewport_rect.truncate().truncate()
                    + viewport_uv * Vec2::new(self.viewport_rect.z, self.viewport_rect.w);
                bounds = bounds.union_point(uv * target);
            }
        }
        let bounds = bounds
            .inflate(self.art_pixel_scale)
            .intersect(Rect::from_corners(Vec2::ZERO, target));
        if bounds.is_empty() {
            return None;
        }
        Some(URect::from_corners(
            bounds.min.floor().as_uvec2(),
            bounds.max.ceil().as_uvec2(),
        ))
    }
}

impl LensingDisplayUniform {
    /// The uniform drawing `lenses` and `discs` over `view`, bending by the
    /// field, or by `backdrop_sources` when built for the backdrop pass.
    fn new(
        view: &DisplayView,
        extracted: &ExtractedLensingField,
        lenses: &[LensData],
        discs: &[DiscData],
        backdrop_sources: &[DeflectionSource],
    ) -> Self {
        let mut uniform = Self {
            clip_from_world: view.clip_from_world,
            world_from_clip: view.clip_from_world.inverse(),
            canvas_center_extent: extracted.canvas_center_extent,
            viewport_rect: view.viewport_rect,
            edge_mirror: view.edge_mirror,
            edge_fallback_color: extracted.edge_fallback_color,
            quantization: extracted.ring_quantization,
            count: lenses.len().min(MAX_LENSES) as u32,
            art_pixel_scale: view.art_pixel_scale,
            disc_count: discs.len().min(MAX_DISCS) as u32,
            backdrop_source_count: backdrop_sources.len().min(MAX_BACKDROP_SOURCES) as u32,
            lens_falloff: extracted.lens_falloff,
            force_scale: extracted.force_scale,
            target_size: view.target_size.unwrap_or(UVec2::ONE).as_vec2(),
            ..default()
        };
        for (slot, lens) in uniform.lenses.iter_mut().zip(lenses) {
            *slot = *lens;
        }
        for (slot, disc) in uniform.discs.iter_mut().zip(discs) {
            *slot = *disc;
        }
        for (slot, source) in uniform.backdrop_sources.iter_mut().zip(backdrop_sources) {
            *slot = *source;
        }
        uniform
    }
}

/// Persistent GPU buffers for [`LensingDisplayUniform`], written once per
/// frame: one for the pass over the whole scene, one for the backdrop pass.
/// Each pass's discs are drawn from its buffer, inside its disc scissor.
#[derive(Resource, Default)]
struct LensingDisplayUniforms {
    scene: UniformBuffer<LensingDisplayUniform>,
    backdrop: UniformBuffer<LensingDisplayUniform>,
    scene_disc_scissor: Option<URect>,
    backdrop_disc_scissor: Option<URect>,
}

/// Builds the per-frame display uniforms from the extracted lens field and the
/// player camera's view-projection.
fn prepare_lensing_display_uniforms(
    mut uniforms: ResMut<LensingDisplayUniforms>,
    extracted: Res<ExtractedLensingField>,
    views: Query<(&ExtractedView, &ExtractedCamera), With<LensingHoleCamera>>,
    render_device: Res<RenderDevice>,
    render_queue: Res<RenderQueue>,
) {
    let (clip_from_world, viewport_rect, edge_mirror, art_pixel_scale, target_size) = views
        .iter()
        .next()
        .map(|(ev, cam)| {
            let cfworld = ev
                .clip_from_world
                .unwrap_or_else(|| ev.clip_from_view * ev.world_from_view.to_matrix().inverse());

            // The display pass renders to the full target texture (no GPU viewport
            // set on the render pass). When the camera has a sub-window viewport
            // (e.g. the dev inspector clips the game area), the projection matrices
            // are sized to the viewport, not the full target. The shader must know
            // the viewport's position and extent within the full target so it can
            // correctly map full-target UVs to viewport-relative NDC.
            let vp_rect = match (cam.physical_viewport_size, cam.physical_target_size) {
                (Some(vp_size), Some(target_size)) if target_size.x > 0 && target_size.y > 0 => {
                    let origin = cam
                        .viewport
                        .as_ref()
                        .map_or(UVec2::ZERO, |v| v.physical_position);
                    Vec4::new(
                        origin.x as f32 / target_size.x as f32,
                        origin.y as f32 / target_size.y as f32,
                        vp_size.x as f32 / target_size.x as f32,
                        vp_size.y as f32 / target_size.y as f32,
                    )
                }
                _ => Vec4::new(0.0, 0.0, 1.0, 1.0),
            };

            // Mirror guard-band width, converted from screen pixels to per-axis
            // full-target UV so the shader can measure how far a deflected
            // sample lands past the rendered region. `z` flags mirroring on.
            let mirror = match cam.physical_target_size {
                Some(target_size) if target_size.x > 0 && target_size.y > 0 => {
                    let enabled = if extracted.edge_mirror_px > 0.0 {
                        1.0
                    } else {
                        0.0
                    };
                    Vec4::new(
                        extracted.edge_mirror_px / target_size.x as f32,
                        extracted.edge_mirror_px / target_size.y as f32,
                        enabled,
                        0.0,
                    )
                }
                _ => Vec4::ZERO,
            };

            // Art-pixel scale: physical pixels per art pixel, derived from the
            // orthographic projection width and the physical viewport. Rounding
            // to an integer gives the same N that `art_pixel_size(wpp)` would
            // compute on the GPU, but pinned to the CPU-side projection so the
            // pixel grid keeps a fixed screen-space block size even if the
            // GPU-derived wpp drifts (e.g. when the projection shifts
            // mid-animation).
            let proj_scale_x = ev.clip_from_view.x_axis.x;
            let art_px = if proj_scale_x.abs() > f32::EPSILON {
                let area_width = 2.0 / proj_scale_x;
                let physical_width = cam
                    .physical_viewport_size
                    .map_or(area_width, |s| s.x as f32);
                (physical_width / area_width).round().max(1.0)
            } else {
                4.0
            };

            (cfworld, vp_rect, mirror, art_px, cam.physical_target_size)
        })
        .unwrap_or((
            Mat4::IDENTITY,
            Vec4::new(0.0, 0.0, 1.0, 1.0),
            Vec4::ZERO,
            4.0,
            None,
        ));

    let view = DisplayView {
        clip_from_world,
        viewport_rect,
        edge_mirror,
        art_pixel_scale,
        target_size,
    };

    let count = (extracted.lens_count as usize).min(MAX_LENSES);
    let lenses: Vec<LensData> = (0..count)
        .map(|i| LensData {
            center_size_shadow: extracted.lens_center_size_shadow[i],
            strength_ring: extracted.lens_strength_ring[i],
            photon_ring_color: extracted.lens_photon_ring_color[i],
            black_color: extracted.lens_black_color[i],
            ring_colors: extracted.lens_ring_colors[i],
            ring_pattern: extracted.lens_ring_pattern[i],
            ring_edge: extracted.lens_ring_edge[i],
        })
        .collect();
    let disc_count = (extracted.disc_count as usize).min(MAX_DISCS);
    let scene_discs = &extracted.discs[..disc_count];
    uniforms.scene_disc_scissor = view.disc_scissor(scene_discs);
    uniforms.scene.set(LensingDisplayUniform::new(
        &view,
        &extracted,
        &lenses,
        scene_discs,
        &[],
    ));
    uniforms.scene.write_buffer(&render_device, &render_queue);

    let backdrop = &extracted.backdrop;
    uniforms.backdrop_disc_scissor = backdrop
        .cut_z
        .and_then(|_| view.disc_scissor(&backdrop.discs));
    if backdrop.cut_z.is_some() {
        uniforms.backdrop.set(LensingDisplayUniform::new(
            &view,
            &extracted,
            &backdrop.lenses,
            &backdrop.discs,
            &backdrop.sources,
        ));
        uniforms
            .backdrop
            .write_buffer(&render_device, &render_queue);
    }
}

/// Cached pipeline ids for a view, specialized on its target format: the pass
/// over the whole scene, the backdrop pass, and the accretion discs both draw.
#[derive(Component, Clone, Copy)]
struct LensingDisplayPipelineId {
    scene: CachedRenderPipelineId,
    backdrop: CachedRenderPipelineId,
    discs: CachedRenderPipelineId,
}

fn queue_lensing_display_pipelines(
    mut commands: Commands,
    pipeline_cache: Res<PipelineCache>,
    pipeline: Res<LensingDisplayPipeline>,
    mut specialized: ResMut<SpecializedRenderPipelines<LensingDisplayPipeline>>,
    views: Query<(Entity, &ExtractedView), With<LensingHoleCamera>>,
) {
    for (entity, view) in &views {
        let mut specialize = |kind| {
            specialized.specialize(
                &pipeline_cache,
                &pipeline,
                LensingDisplayPipelineKey {
                    target_format: view.target_format,
                    kind,
                },
            )
        };
        let ids = LensingDisplayPipelineId {
            scene: specialize(DisplayKind::Scene),
            backdrop: specialize(DisplayKind::Backdrop),
            discs: specialize(DisplayKind::Discs),
        };
        commands.entity(entity).insert(ids);
    }
}

/// Which of a frame's two display passes to draw.
#[derive(Clone, Copy, PartialEq, Eq)]
enum LensPass {
    /// Over the whole scene, bending by the field.
    Scene,
    /// Behind the backdrop cut, bending by the backdrop lenses' own shapes.
    Backdrop,
}

/// What a display pass reads, shared by the scene pass and the backdrop pass
/// inside the 2D transparent pass.
#[derive(SystemParam)]
struct LensDraw<'w> {
    extracted: Res<'w, ExtractedLensingField>,
    pipeline_cache: Res<'w, PipelineCache>,
    pipeline: Option<Res<'w, LensingDisplayPipeline>>,
    gpu_images: Res<'w, RenderAssets<GpuImage>>,
    uniforms: Res<'w, LensingDisplayUniforms>,
}

impl LensDraw<'_> {
    /// Whether `pass` has anything to bend or draw this frame. Sources without
    /// a visual lens (rings, lines) still warp; they just draw no disc.
    fn has_work(&self, pass: LensPass) -> bool {
        match pass {
            LensPass::Scene => self.extracted.source_count > 0 || self.extracted.lens_count > 0,
            LensPass::Backdrop => self.extracted.backdrop.cut_z.is_some(),
        }
    }

    /// The compiled pipeline `id`, `None` while it compiles. A compile error is
    /// logged rather than leaving its pass a silent no-op.
    fn render_pipeline(&self, id: CachedRenderPipelineId, label: &str) -> Option<&RenderPipeline> {
        if let CachedPipelineState::Err(e) = self.pipeline_cache.get_render_pipeline_state(id) {
            bevy::log::error!("{label} pipeline error: {e}");
            return None;
        }
        self.pipeline_cache.get_render_pipeline(id)
    }

    /// Draws `pass` over `view_target`, from its current main texture into the
    /// other one.
    fn draw(
        &self,
        ctx: &mut RenderContext,
        view_target: &ViewTarget,
        ids: &LensingDisplayPipelineId,
        pass: LensPass,
    ) {
        if !self.has_work(pass) {
            return;
        }
        let Some(pipeline) = self.pipeline.as_deref() else {
            return;
        };
        let (pipeline_id, uniforms, label) = match pass {
            LensPass::Scene => (ids.scene, &self.uniforms.scene, "lensing_display_pass"),
            LensPass::Backdrop => (
                ids.backdrop,
                &self.uniforms.backdrop,
                "lensing_backdrop_pass",
            ),
        };
        let Some(render_pipeline) = self.render_pipeline(pipeline_id, label) else {
            return;
        };
        let Some(field) = self.gpu_images.get(&self.extracted.velocity_write) else {
            return;
        };
        // Baked palette LUT for the ring-band quantization. Missing only on the
        // first frame before the image uploads; skip the pass until it's ready
        // rather than binding a mismatched texture.
        let Some(lut) = self.gpu_images.get(&self.extracted.ring_quantization_lut) else {
            return;
        };
        let Some(uniform_binding) = uniforms.binding() else {
            return;
        };

        let post_process = view_target.post_process_write();
        let layout = self.pipeline_cache.get_bind_group_layout(&pipeline.layout);
        let bind_group = ctx.render_device().create_bind_group(
            "lensing_display_bind_group",
            &layout,
            &BindGroupEntries::sequential((
                post_process.source,
                &pipeline.scene_sampler,
                &field.texture_view,
                &pipeline.field_sampler,
                uniform_binding,
                &lut.texture_view,
            )),
        );

        let mut render_pass = ctx.begin_tracked_render_pass(RenderPassDescriptor {
            label: Some(label),
            color_attachments: &[Some(RenderPassColorAttachment {
                view: post_process.destination,
                resolve_target: None,
                ops: Operations::default(),
                depth_slice: None,
            })],
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        render_pass.set_render_pipeline(render_pipeline);
        render_pass.set_bind_group(0, &bind_group, &[]);
        render_pass.draw(0..3, 0..1);
    }

    /// Blends `pass`'s accretion discs over `view_target`, inside the discs'
    /// scissor. Run right after `pass`, so the discs cover their own warp.
    fn draw_discs(
        &self,
        ctx: &mut RenderContext,
        view_target: &ViewTarget,
        ids: &LensingDisplayPipelineId,
        pass: LensPass,
    ) {
        let (uniforms, scissor) = match pass {
            LensPass::Scene => (&self.uniforms.scene, self.uniforms.scene_disc_scissor),
            LensPass::Backdrop => (&self.uniforms.backdrop, self.uniforms.backdrop_disc_scissor),
        };
        let Some(scissor) = scissor else {
            return;
        };
        let Some(pipeline) = self.pipeline.as_deref() else {
            return;
        };
        let Some(render_pipeline) = self.render_pipeline(ids.discs, "lensing_disc_pass") else {
            return;
        };
        let Some(lut) = self.gpu_images.get(&self.extracted.ring_quantization_lut) else {
            return;
        };
        let Some(uniform_binding) = uniforms.binding() else {
            return;
        };

        let layout = self
            .pipeline_cache
            .get_bind_group_layout(&pipeline.disc_layout);
        let bind_group = ctx.render_device().create_bind_group(
            "lensing_disc_bind_group",
            &layout,
            &BindGroupEntries::with_indices((
                (DISPLAY_UNIFORM_BINDING, uniform_binding),
                (PALETTE_LUT_BINDING, &lut.texture_view),
            )),
        );

        let mut render_pass = ctx.begin_tracked_render_pass(RenderPassDescriptor {
            label: Some("lensing_disc_pass"),
            color_attachments: &[Some(view_target.get_color_attachment())],
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        render_pass.set_render_pipeline(render_pipeline);
        render_pass.set_bind_group(0, &bind_group, &[]);
        render_pass.set_scissor_rect(
            scissor.min.x,
            scissor.min.y,
            scissor.width(),
            scissor.height(),
        );
        render_pass.draw(0..3, 0..1);
    }
}

/// Warps the current view's target by the deflection field.
fn lensing_display_pass(
    view: ViewQuery<(&ViewTarget, &LensingDisplayPipelineId)>,
    lens: LensDraw,
    mut ctx: RenderContext,
) {
    let (view_target, ids) = view.into_inner();
    lens.draw(&mut ctx, view_target, ids, LensPass::Scene);
    lens.draw_discs(&mut ctx, view_target, ids, LensPass::Scene);
}

/// Index of the first phase item drawn after the backdrop pass: the first whose
/// sort key lies in front of `cut`, moved back to the head of the batch it
/// falls in, since a batch is drawn whole from its head. Items are the sorted
/// phase's `(sort key, batch range)` pairs.
fn backdrop_split(items: impl IntoIterator<Item = (f32, Range<u32>)>, cut: f32) -> usize {
    let mut batch_head = 0;
    let mut batch_end = 0;
    let mut count = 0;
    for (index, (sort_key, batch)) in items.into_iter().enumerate() {
        if sort_key > cut {
            return if index < batch_end { batch_head } else { index };
        }
        if index >= batch_end && !batch.is_empty() {
            batch_head = index;
            batch_end = index + batch.len();
        }
        count = index + 1;
    }
    count
}

/// The view a 2D main-pass system draws, as `ViewQuery` hands it over.
type MainPassView = (
    &'static ExtractedCamera,
    &'static ExtractedView,
    &'static ViewTarget,
    &'static ViewDepthTexture,
    Option<&'static LensingDisplayPipelineId>,
);

/// One view's transparent 2D phase and the attachments it draws into.
struct TransparentPhase2d<'a, 'l> {
    world: &'a World,
    entity: Entity,
    camera: &'a ExtractedCamera,
    target: &'a ViewTarget,
    depth: &'a ViewDepthTexture,
    ids: Option<&'a LensingDisplayPipelineId>,
    phase: &'a SortedRenderPhase<Transparent2d>,
    lens: &'a LensDraw<'l>,
}

impl<'a, 'l> TransparentPhase2d<'a, 'l> {
    fn new<'w: 'a, 's: 'a>(
        world: &'a World,
        view: ViewQuery<'w, 's, MainPassView>,
        phases: &'a ViewSortedRenderPhases<Transparent2d>,
        lens: &'a LensDraw<'l>,
    ) -> Option<Self> {
        let entity = view.entity();
        let (camera, extracted_view, target, depth, ids) = view.into_inner();
        Some(Self {
            world,
            entity,
            camera,
            target,
            depth,
            ids,
            phase: phases.get(&extracted_view.retained_view_entity)?,
            lens,
        })
    }

    /// The backdrop pass's pipelines and the index of the first phase item in
    /// front of its cut, or `None` with no backdrop lens to draw this frame.
    /// Under MSAA (the warp would be lost in the resolve) it is skipped.
    fn backdrop_split(&self) -> Option<(&'a LensingDisplayPipelineId, usize)> {
        let ids = self
            .ids
            .filter(|_| self.lens.has_work(LensPass::Backdrop))?;
        let cut = self.lens.extracted.backdrop.cut_z?;
        if self.target.sampled_main_texture().is_some() {
            warn_once!("backdrop lenses need MSAA off; drawing them unbent by Z");
            return None;
        }
        let split = backdrop_split(
            self.phase
                .items
                .values()
                .map(|item| (item.sort_key.0, item.batch_range().clone())),
            cut,
        );
        Some((ids, split))
    }

    /// Draws the phase items in `range` into the view's main texture.
    fn draw(&self, ctx: &mut RenderContext, range: Range<usize>, label: &'static str) {
        let diagnostics = ctx.diagnostic_recorder();
        let diagnostics = diagnostics.as_deref();
        let color_attachments = [Some(self.target.get_color_attachment())];
        // Stored rather than discarded, as Bevy's pass does, so the passes
        // after this one keep the depth buffer (bevyengine/bevy#3776).
        let depth_stencil_attachment = Some(self.depth.get_attachment(StoreOp::Store));
        let mut render_pass = ctx.begin_tracked_render_pass(RenderPassDescriptor {
            label: Some(label),
            color_attachments: &color_attachments,
            depth_stencil_attachment,
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        let pass_span = diagnostics.pass_span(&mut render_pass, label);
        if let Some(viewport) = self.camera.viewport.as_ref() {
            render_pass.set_camera_viewport(viewport);
        }
        if !range.is_empty()
            && let Err(err) =
                self.phase
                    .render_range(&mut render_pass, self.world, self.entity, range)
        {
            error!("Error encountered while rendering the transparent 2D phase {err:?}");
        }
        pass_span.end(&mut render_pass);
    }
}

/// The backdrop: the transparent items at or behind the backdrop cut, warped by
/// the backdrop lenses. Runs before the opaque pass, so opaque and alpha-masked
/// items (terrain) cover it like every transparent item in front of the cut.
/// Being first, it clears the view's color and depth.
fn backdrop_pass_2d(
    world: &World,
    view: ViewQuery<MainPassView>,
    phases: Res<ViewSortedRenderPhases<Transparent2d>>,
    lens: LensDraw,
    mut ctx: RenderContext,
) {
    let Some(phase) = TransparentPhase2d::new(world, view, &phases, &lens) else {
        return;
    };
    let Some((ids, split)) = phase.backdrop_split() else {
        return;
    };
    phase.draw(&mut ctx, 0..split, "main_transparent_pass_2d_backdrop");
    lens.draw(&mut ctx, phase.target, ids, LensPass::Backdrop);
    lens.draw_discs(&mut ctx, phase.target, ids, LensPass::Backdrop);
}

/// Bevy's `main_transparent_pass_2d`, less the items `backdrop_pass_2d` drew.
fn main_transparent_pass_2d_front(
    world: &World,
    view: ViewQuery<MainPassView>,
    phases: Res<ViewSortedRenderPhases<Transparent2d>>,
    lens: LensDraw,
    mut ctx: RenderContext,
) {
    let Some(phase) = TransparentPhase2d::new(world, view, &phases, &lens) else {
        return;
    };
    let start = phase.backdrop_split().map_or(0, |(_, split)| split);
    phase.draw(
        &mut ctx,
        start..phase.phase.items.len(),
        "main_transparent_pass_2d",
    );
}

/// Which display pipeline to build.
#[derive(PartialEq, Eq, Hash, Clone, Copy)]
enum DisplayKind {
    /// The lens pass over the whole scene, bending by the field.
    Scene,
    /// The lens pass behind the backdrop cut, bending by `backdrop_sources`.
    Backdrop,
    /// The accretion discs, blended over either lens pass.
    Discs,
}

#[derive(PartialEq, Eq, Hash, Clone, Copy)]
struct LensingDisplayPipelineKey {
    target_format: TextureFormat,
    kind: DisplayKind,
}

/// Bindings of `lensing_display.wgsl` the disc pass reads.
const DISPLAY_UNIFORM_BINDING: u32 = 4;
const PALETTE_LUT_BINDING: u32 = 5;

#[derive(Resource)]
struct LensingDisplayPipeline {
    layout: BindGroupLayoutDescriptor,
    /// The uniform and palette LUT only: the disc pass reads no scene.
    disc_layout: BindGroupLayoutDescriptor,
    scene_sampler: Sampler,
    field_sampler: Sampler,
    shader: Handle<Shader>,
    fullscreen_shader: FullscreenShader,
}

impl FromWorld for LensingDisplayPipeline {
    fn from_world(world: &mut World) -> Self {
        let render_device = world.resource::<RenderDevice>();

        let layout = BindGroupLayoutDescriptor::new(
            "lensing_display_bind_group_layout",
            &BindGroupLayoutEntries::sequential(
                ShaderStages::FRAGMENT,
                (
                    // Lit scene (post-process source).
                    texture_2d(TextureSampleType::Float { filterable: true }),
                    sampler(SamplerBindingType::Filtering),
                    // Deflection field (world-space offsets per texel).
                    texture_2d(TextureSampleType::Float { filterable: true }),
                    sampler(SamplerBindingType::Filtering),
                    uniform_buffer::<LensingDisplayUniform>(false),
                    // Baked nearest-palette LUT (Rgba32Float, unfilterable),
                    // point-loaded in the shader so no sampler is bound.
                    texture_3d(TextureSampleType::Float { filterable: false }),
                ),
            ),
        );

        let disc_layout = BindGroupLayoutDescriptor::new(
            "lensing_disc_bind_group_layout",
            &BindGroupLayoutEntries::with_indices(
                ShaderStages::FRAGMENT,
                (
                    (
                        DISPLAY_UNIFORM_BINDING,
                        uniform_buffer::<LensingDisplayUniform>(false),
                    ),
                    (
                        PALETTE_LUT_BINDING,
                        texture_3d(TextureSampleType::Float { filterable: false }),
                    ),
                ),
            ),
        );

        // Clamp to edge so deflected samples off the screen read the border
        // rather than wrapping.
        let make_sampler = |label: &'static str| {
            render_device.create_sampler(&SamplerDescriptor {
                label: Some(label),
                mag_filter: FilterMode::Linear,
                min_filter: FilterMode::Linear,
                ..Default::default()
            })
        };
        let scene_sampler = make_sampler("lensing_display_scene_sampler");
        let field_sampler = make_sampler("lensing_display_field_sampler");

        let shader = world.load_asset(DISPLAY_SHADER);
        let fullscreen_shader = FullscreenShader::from_world(world);

        Self {
            layout,
            disc_layout,
            scene_sampler,
            field_sampler,
            shader,
            fullscreen_shader,
        }
    }
}

impl SpecializedRenderPipeline for LensingDisplayPipeline {
    type Key = LensingDisplayPipelineKey;

    fn specialize(&self, key: Self::Key) -> RenderPipelineDescriptor {
        let (label, shader_defs, layout, entry_point, blend) = match key.kind {
            DisplayKind::Scene => (
                "lensing_display_pipeline",
                vec![],
                &self.layout,
                "fragment",
                None,
            ),
            DisplayKind::Backdrop => (
                "lensing_backdrop_pipeline",
                vec!["BACKDROP".into()],
                &self.layout,
                "fragment",
                None,
            ),
            DisplayKind::Discs => (
                "lensing_disc_pipeline",
                vec![],
                &self.disc_layout,
                "disc_fragment",
                Some(BlendState::PREMULTIPLIED_ALPHA_BLENDING),
            ),
        };
        RenderPipelineDescriptor {
            label: Some(label.into()),
            layout: vec![layout.clone()],
            vertex: self.fullscreen_shader.to_vertex_state(),
            fragment: Some(FragmentState {
                shader: self.shader.clone(),
                shader_defs,
                entry_point: Some(entry_point.into()),
                targets: vec![Some(ColorTargetState {
                    format: key.target_format,
                    blend,
                    write_mask: ColorWrites::ALL,
                })],
            }),
            primitive: PrimitiveState::default(),
            depth_stencil: None,
            multisample: MultisampleState::default(),
            immediate_size: 0,
            zero_initialize_workgroup_memory: false,
        }
    }
}

/// System set holding the lensing display pass in the [`Core2d`] schedule.
///
/// Exposed so the host can order it relative to other post-process passes, e.g.
/// `app.render_after(Core2d, LensingDisplaySystems, RcCompositeSystems)` to warp the
/// lit scene.
#[derive(Debug, Hash, PartialEq, Eq, Clone, SystemSet)]
pub struct LensingDisplaySystems;

/// Registers the full-screen lensing display pass as a post-process pass.
///
/// By default it runs between the main pass and the post-processing stack. The
/// host can refine the ordering — e.g. place it after a lighting composite so it
/// warps lit pixels — via [`LensingDisplaySystems`].
pub(crate) struct LensingDisplayPlugin;

impl Plugin for LensingDisplayPlugin {
    fn build(&self, app: &mut App) {
        // The shader is embedded by `material::MaterialsPlugin`, which this
        // plugin is added alongside.
        app.add_plugins(ExtractComponentPlugin::<LensingHoleCamera>::default());
        // Default placement: a full-screen pass between the main pass and the
        // post-processing stack. The host can additionally order it after a
        // lighting pass so it warps lit pixels — see [`LensingDisplaySystems`].
        app.add_post_process_pass(Core2d, LensingDisplaySystems, lensing_display_pass);
        app.render_between(
            Core2d,
            LensingDisplaySystems,
            Core2dSystems::MainPass,
            Core2dSystems::PostProcess,
        );

        let Some(render_app) = app.get_sub_app_mut(RenderApp) else {
            return;
        };
        render_app
            .init_resource::<LensingDisplayUniforms>()
            .init_resource::<SpecializedRenderPipelines<LensingDisplayPipeline>>()
            .add_systems(
                Render,
                (
                    prepare_lensing_display_uniforms.in_set(RenderSystems::Prepare),
                    queue_lensing_display_pipelines
                        .in_set(RenderSystems::Queue)
                        .run_if(resource_exists::<LensingDisplayPipeline>),
                ),
            );
    }

    fn finish(&self, app: &mut App) {
        let Some(render_app) = app.get_sub_app_mut(RenderApp) else {
            return;
        };
        render_app.init_resource::<LensingDisplayPipeline>();

        // Swap Bevy's transparent pass for the one that can split around the
        // backdrop pass. `finish` runs once every plugin has built, so the
        // core pipeline has added the pass by now.
        match render_app.remove_systems_in_set(
            Core2d,
            main_transparent_pass_2d,
            ScheduleCleanupPolicy::RemoveSystemsOnly,
        ) {
            Ok(_) => {
                render_app.add_systems(
                    Core2d,
                    (
                        backdrop_pass_2d.before(main_opaque_pass_2d),
                        main_transparent_pass_2d_front.after(main_opaque_pass_2d),
                    )
                        .in_set(Core2dSystems::MainPass),
                );
            }
            Err(err) => {
                bevy::log::error!(
                    "lensing: cannot replace the 2D transparent pass, backdrop lenses stay unbent by Z: {err}"
                );
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Unbatched items: one instance each.
    fn single(keys: &[f32]) -> Vec<(f32, Range<u32>)> {
        keys.iter()
            .enumerate()
            .map(|(i, &key)| (key, i as u32..i as u32 + 1))
            .collect()
    }

    #[test]
    fn splits_before_the_first_item_in_front_of_the_cut() {
        assert_eq!(
            backdrop_split(single(&[-3.0, -2.0, -1.0, 0.0, 1.0]), -1.5),
            2
        );
    }

    #[test]
    fn items_at_the_cut_are_drawn_behind_it() {
        assert_eq!(backdrop_split(single(&[-3.0, -2.0, -2.0, 0.0]), -2.0), 3);
    }

    #[test]
    fn a_cut_past_every_item_draws_them_all_behind_it() {
        assert_eq!(backdrop_split(single(&[-3.0, -2.0]), 5.0), 2);
        assert_eq!(backdrop_split(single(&[]), 5.0), 0);
    }

    #[test]
    fn a_batch_straddling_the_cut_is_drawn_whole_after_it() {
        // Items 1..4 are one batch headed by item 1; the cut falls after item 2.
        let items = vec![
            (-5.0, 0..1),
            (-3.0, 1..4),
            (-2.0, 0..0),
            (1.0, 0..0),
            (2.0, 4..5),
        ];
        assert_eq!(backdrop_split(items, -2.0), 1);
    }

    #[test]
    fn a_batch_ending_at_the_cut_stays_behind_it() {
        let items = vec![(-3.0, 0..2), (-2.0, 0..0), (1.0, 2..3)];
        assert_eq!(backdrop_split(items, -2.0), 2);
    }

    /// A camera at the origin showing `half` world units either side of it
    /// across a `target` of physical pixels.
    fn view(half: Vec2, target: UVec2) -> DisplayView {
        DisplayView {
            clip_from_world: Mat4::orthographic_rh(-half.x, half.x, -half.y, half.y, -1.0, 1.0),
            viewport_rect: Vec4::new(0.0, 0.0, 1.0, 1.0),
            edge_mirror: Vec4::ZERO,
            art_pixel_scale: 1.0,
            target_size: Some(target),
        }
    }

    fn disc(center: Vec2, reach: f32) -> DiscData {
        DiscData {
            center_rotation_bound: center.extend(0.0).extend(reach),
            ..default()
        }
    }

    #[test]
    fn the_disc_scissor_covers_the_disc_bound_on_screen() {
        let view = view(Vec2::new(100.0, 50.0), UVec2::new(200, 100));
        let scissor = view.disc_scissor(&[disc(Vec2::new(20.0, 10.0), 5.0)]);
        // World +y is up; pixel rows count down from the top.
        assert_eq!(
            scissor,
            Some(URect::from_corners(
                UVec2::new(114, 34),
                UVec2::new(126, 46)
            ))
        );
    }

    #[test]
    fn the_disc_scissor_spans_every_disc_and_stays_on_the_target() {
        let view = view(Vec2::new(100.0, 50.0), UVec2::new(200, 100));
        let scissor = view.disc_scissor(&[
            disc(Vec2::new(-90.0, 0.0), 20.0),
            disc(Vec2::new(50.0, 0.0), 5.0),
        ]);
        assert_eq!(
            scissor,
            Some(URect::from_corners(UVec2::new(0, 29), UVec2::new(156, 71)))
        );
    }

    #[test]
    fn no_disc_on_the_target_draws_no_disc_pass() {
        let view = view(Vec2::new(100.0, 50.0), UVec2::new(200, 100));
        assert_eq!(view.disc_scissor(&[]), None);
        assert_eq!(view.disc_scissor(&[disc(Vec2::new(500.0, 0.0), 5.0)]), None);
    }
}
