// Extraction of lensing data from the main world into the render world.
//
// `ExtractedLensingField` is a render-world resource rebuilt each frame from
// the main-world `LensingFieldExtractSource`; the display pass reads it.

use bevy::{
    prelude::*,
    render::extract_resource::{ExtractResource, ExtractResourcePlugin},
};

use crate::{
    ColorQuantizeUniforms, DiscData, LensData, MAX_DISCS, MAX_LENSES, MAX_RING_COLORS,
    lensing_field::{
        LensingFieldSettings,
        sources::{DeflectionSource, MAX_DEFLECTION_SOURCES},
    },
};

/// Maximum number of [`BackdropLens`](crate::BackdropLens) deflection sources
/// the backdrop pass bends by in one frame. Kept in sync with the
/// `array<DeflectionSource, …>` size of `backdrop_sources` in
/// `lensing_display.wgsl`.
pub const MAX_BACKDROP_SOURCES: usize = 8;

/// The lenses drawn behind the scene: every [`BackdropLens`](crate::BackdropLens)
/// in view, gathered apart from the shared field.
///
/// The backdrop pass draws these between the 2D layers at or behind
/// `cut_z` and the layers in front of it, bending by `sources`, so nothing
/// drawn in front of the cut is bent.
#[derive(Clone, Default)]
pub struct BackdropLensing {
    /// World Z of the frontmost backdrop lens in view; `None` when none is in
    /// view, which leaves the 2D pass whole.
    pub cut_z: Option<f32>,
    /// Photon ring and event-horizon visuals, the shadow colour pre-snapped to
    /// the ring palette.
    pub lenses: Vec<LensData>,
    /// Accretion discs drawn over the backdrop warp.
    pub discs: Vec<DiscData>,
    /// `Lens`-shaped deflection sources, in world space.
    pub sources: Vec<DeflectionSource>,
}

impl BackdropLensing {
    /// Raises the cut to `z` if `z` lies in front of it.
    pub fn include_z(&mut self, z: f32) {
        self.cut_z = Some(self.cut_z.map_or(z, |cut| cut.max(z)));
    }
}

/// Render-world snapshot of the settings, source data and visual lens data,
/// extracted once per frame from the main world.
///
/// Two parallel data sets ride along: the `sources` array is the deflection;
/// the `lens_*` arrays are the photon ring / event-horizon disc. A black hole
/// with a lens appears in both; shapes that draw no disc (rings, lines) appear
/// only in `sources`.
#[derive(Resource, Clone)]
pub struct ExtractedLensingField {
    pub force_scale: f32,
    /// Falloff exponent shared by every `Lens` source. See
    /// [`LensingFieldSettings::lens_falloff`](crate::LensingFieldSettings::lens_falloff).
    pub lens_falloff: f32,
    /// Mirrored guard-band width in screen pixels for the display pass. See
    /// [`LensingFieldSettings::edge_mirror_px`].
    pub edge_mirror_px: f32,
    /// Linear-RGBA fallback color blended beyond the mirrored guard band. See
    /// [`LensingFieldSettings::edge_fallback_color`].
    pub edge_fallback_color: Vec4,
    /// Shape-tagged deflection sources.
    pub sources: [DeflectionSource; MAX_DEFLECTION_SOURCES],
    /// Number of populated entries in `sources`.
    pub source_count: u32,
    pub lens_center_size_shadow: [Vec4; MAX_LENSES],
    pub lens_strength_ring: [Vec4; MAX_LENSES],
    pub lens_photon_ring_color: [Vec4; MAX_LENSES],
    pub lens_black_color: [Vec4; MAX_LENSES],
    pub lens_ring_colors: [[Vec4; MAX_RING_COLORS]; MAX_LENSES],
    pub lens_ring_pattern: [Vec4; MAX_LENSES],
    pub lens_ring_edge: [Vec4; MAX_LENSES],
    pub lens_ring_motion: [Vec4; MAX_LENSES],
    /// Palette for quantizing the photon-ring / shadow-edge region of the
    /// display pass. `palette_size == 0` disables quantization.
    pub ring_quantization: ColorQuantizeUniforms,
    /// Baked nearest-palette lookup table for `ring_quantization`, sampled by
    /// the display pass in place of the per-pixel Oklab search.
    pub ring_quantization_lut: Handle<Image>,
    /// Number of populated entries in the visual `lens_*` arrays.
    pub lens_count: u32,
    /// Accretion discs the display pass draws over its warp.
    pub discs: [DiscData; MAX_DISCS],
    /// Number of populated entries in `discs`.
    pub disc_count: u32,
    /// Lenses drawn behind the scene, apart from the field.
    pub backdrop: BackdropLensing,
}

impl Default for ExtractedLensingField {
    fn default() -> Self {
        Self {
            force_scale: 1.0,
            lens_falloff: 1.0,
            edge_mirror_px: 16.0,
            edge_fallback_color: Vec4::ZERO,
            sources: [DeflectionSource::default(); MAX_DEFLECTION_SOURCES],
            source_count: 0,
            lens_center_size_shadow: [Vec4::ZERO; MAX_LENSES],
            lens_strength_ring: [Vec4::ZERO; MAX_LENSES],
            lens_photon_ring_color: [Vec4::ZERO; MAX_LENSES],
            lens_black_color: [Vec4::ZERO; MAX_LENSES],
            lens_ring_colors: [[Vec4::ZERO; MAX_RING_COLORS]; MAX_LENSES],
            lens_ring_pattern: [Vec4::ZERO; MAX_LENSES],
            lens_ring_edge: [Vec4::ZERO; MAX_LENSES],
            lens_ring_motion: [Vec4::ZERO; MAX_LENSES],
            ring_quantization: ColorQuantizeUniforms::default(),
            ring_quantization_lut: Handle::default(),
            lens_count: 0,
            discs: [DiscData::default(); MAX_DISCS],
            disc_count: 0,
            backdrop: BackdropLensing::default(),
        }
    }
}

/// Wrapper so `LensingFieldExtractSource` can be used with `ExtractResourcePlugin`.
///
/// Pairs `LensingFieldSettings` with the per-frame lens array from
/// `drive_lensing` in the main world, writing them together into one
/// render-world resource.
#[derive(Resource, Clone)]
pub struct LensingFieldExtractSource {
    pub settings: LensingFieldSettings,
    /// Shape-tagged deflection sources. Filled by
    /// `drive_lensing` (black-hole `Lens` sources) then `pack_deflection_sources`
    /// (generic shapes).
    pub sources: [DeflectionSource; MAX_DEFLECTION_SOURCES],
    pub source_count: u32,
    pub lens_count: u32,
    pub lens_center_size_shadow: [Vec4; MAX_LENSES],
    pub lens_strength_ring: [Vec4; MAX_LENSES],
    pub lens_photon_ring_color: [Vec4; MAX_LENSES],
    pub lens_black_color: [Vec4; MAX_LENSES],
    pub lens_ring_colors: [[Vec4; MAX_RING_COLORS]; MAX_LENSES],
    pub lens_ring_pattern: [Vec4; MAX_LENSES],
    pub lens_ring_edge: [Vec4; MAX_LENSES],
    pub lens_ring_motion: [Vec4; MAX_LENSES],
    pub ring_quantization: ColorQuantizeUniforms,
    /// Baked nearest-palette LUT for `ring_quantization`, rebuilt only when the
    /// palette changes (see `drive_lensing`).
    pub ring_quantization_lut: Handle<Image>,
    /// Accretion discs, filled by `drive_lensing`.
    pub discs: [DiscData; MAX_DISCS],
    pub disc_count: u32,
    /// Lenses drawn behind the scene. Reset with its visuals by
    /// `drive_lensing`, then given its deflection sources by
    /// `pack_deflection_sources`.
    pub backdrop: BackdropLensing,
}

impl Default for LensingFieldExtractSource {
    fn default() -> Self {
        Self {
            settings: LensingFieldSettings::default(),
            sources: [DeflectionSource::default(); MAX_DEFLECTION_SOURCES],
            source_count: 0,
            lens_count: 0,
            lens_center_size_shadow: [Vec4::ZERO; MAX_LENSES],
            lens_strength_ring: [Vec4::ZERO; MAX_LENSES],
            lens_photon_ring_color: [Vec4::ZERO; MAX_LENSES],
            lens_black_color: [Vec4::ZERO; MAX_LENSES],
            lens_ring_colors: [[Vec4::ZERO; MAX_RING_COLORS]; MAX_LENSES],
            lens_ring_pattern: [Vec4::ZERO; MAX_LENSES],
            lens_ring_edge: [Vec4::ZERO; MAX_LENSES],
            lens_ring_motion: [Vec4::ZERO; MAX_LENSES],
            ring_quantization: ColorQuantizeUniforms::default(),
            ring_quantization_lut: Handle::default(),
            discs: [DiscData::default(); MAX_DISCS],
            disc_count: 0,
            backdrop: BackdropLensing::default(),
        }
    }
}

impl LensingFieldExtractSource {
    /// Overwrites the deflection-source array with `sources`, capping at
    /// [`MAX_DEFLECTION_SOURCES`] and `warn!`-ing on any drop so a full array
    /// never silently reads as complete coverage.
    pub fn set_sources(&mut self, sources: &[DeflectionSource]) {
        let count = sources.len().min(MAX_DEFLECTION_SOURCES);
        if sources.len() > MAX_DEFLECTION_SOURCES {
            warn!(
                "deflection source array full ({MAX_DEFLECTION_SOURCES}); dropped {} source(s)",
                sources.len() - MAX_DEFLECTION_SOURCES
            );
        }
        self.sources = [DeflectionSource::default(); MAX_DEFLECTION_SOURCES];
        self.sources[..count].copy_from_slice(&sources[..count]);
        self.source_count = count as u32;
    }
}

impl ExtractResource for LensingFieldExtractSource {
    type Source = LensingFieldExtractSource;

    fn extract_resource(source: &Self::Source) -> Self {
        source.clone()
    }
}

/// Plugin that registers the extraction pipeline.
pub(crate) struct LensingFieldExtractPlugin;

impl Plugin for LensingFieldExtractPlugin {
    fn build(&self, app: &mut App) {
        app.init_resource::<LensingFieldExtractSource>();
        app.add_plugins(ExtractResourcePlugin::<LensingFieldExtractSource>::default());

        // Populate `ExtractedLensingField` in the render world from the
        // extracted source. This system runs in `ExtractSchedule`, so the
        // render-world resource is ready before Prepare.
        let Some(render_app) = app.get_sub_app_mut(bevy::render::RenderApp) else {
            return;
        };

        render_app.init_resource::<ExtractedLensingField>();
        render_app.add_systems(
            bevy::render::ExtractSchedule,
            rebuild_extracted_lensing_field.run_if(resource_exists::<LensingFieldExtractSource>),
        );
    }
}

fn rebuild_extracted_lensing_field(
    source: Res<LensingFieldExtractSource>,
    mut extracted: ResMut<ExtractedLensingField>,
) {
    *extracted = ExtractedLensingField {
        force_scale: source.settings.force_scale,
        lens_falloff: source.settings.lens_falloff,
        edge_mirror_px: source.settings.edge_mirror_px,
        edge_fallback_color: source.settings.edge_fallback_color,
        sources: source.sources,
        source_count: source.source_count,
        lens_center_size_shadow: source.lens_center_size_shadow,
        lens_strength_ring: source.lens_strength_ring,
        lens_photon_ring_color: source.lens_photon_ring_color,
        lens_ring_colors: source.lens_ring_colors,
        lens_ring_pattern: source.lens_ring_pattern,
        lens_ring_edge: source.lens_ring_edge,
        lens_ring_motion: source.lens_ring_motion,
        lens_black_color: source.lens_black_color,
        ring_quantization: source.ring_quantization,
        ring_quantization_lut: source.ring_quantization_lut.clone(),
        lens_count: source.lens_count,
        discs: source.discs,
        disc_count: source.disc_count,
        backdrop: source.backdrop.clone(),
    };
}

// ── Helper called by drive_lensing ───────────────────────────────────────────

/// Populates the extract source from the gathered lens array.
///
/// Called from `drive_lensing` each frame after culling and sorting survivors.
pub fn update_lensing_field_source(
    source: &mut LensingFieldExtractSource,
    settings: &LensingFieldSettings,
    lenses: &[LensData],
    discs: &[DiscData],
    backdrop: BackdropLensing,
    ring_quantization: ColorQuantizeUniforms,
    ring_quantization_lut: Handle<Image>,
) {
    source.settings = settings.clone();
    source.backdrop = backdrop;
    source.lens_count = lenses.len().min(MAX_LENSES) as u32;
    source.ring_quantization = ring_quantization;
    source.ring_quantization_lut = ring_quantization_lut;
    source.disc_count = discs.len().min(MAX_DISCS) as u32;
    source.discs = [DiscData::default(); MAX_DISCS];
    for (slot, disc) in source.discs.iter_mut().zip(discs) {
        *slot = *disc;
    }

    let mut css = [Vec4::ZERO; MAX_LENSES];
    let mut sr = [Vec4::ZERO; MAX_LENSES];
    let mut ring = [Vec4::ZERO; MAX_LENSES];
    let mut black = [Vec4::ZERO; MAX_LENSES];
    let mut ring_colors = [[Vec4::ZERO; MAX_RING_COLORS]; MAX_LENSES];
    let mut ring_pattern = [Vec4::ZERO; MAX_LENSES];
    let mut ring_edge = [Vec4::ZERO; MAX_LENSES];
    let mut ring_motion = [Vec4::ZERO; MAX_LENSES];
    for (i, lens) in lenses.iter().take(MAX_LENSES).enumerate() {
        css[i] = lens.center_size_shadow;
        sr[i] = lens.strength_ring;
        ring[i] = lens.photon_ring_color;
        ring_colors[i] = lens.ring_colors;
        ring_pattern[i] = lens.ring_pattern;
        ring_edge[i] = lens.ring_edge;
        ring_motion[i] = lens.ring_motion;
        black[i] = lens.snapped_to(&ring_quantization).black_color;
    }
    source.lens_center_size_shadow = css;
    source.lens_strength_ring = sr;
    source.lens_photon_ring_color = ring;
    source.lens_black_color = black;
    source.lens_ring_colors = ring_colors;
    source.lens_ring_pattern = ring_pattern;
    source.lens_ring_edge = ring_edge;
    source.lens_ring_motion = ring_motion;
}
