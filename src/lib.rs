//! Shader effects for Bevy: black holes, gravitational lensing, palette
//! quantization, pixelation, nebulae, and pixel-art planets.
//!
//! # Plugins
//!
//! Each effect ships as an independent plugin; add only what you use.
//!
//! - [`BlackHolePlugin`] — Schwarzschild black-hole material (accretion disc, photon ring, Doppler
//!   beaming, relativistic lensing) rendered on a quad. Spawn a [`BlackHole`] component with a
//!   `Transform`; add [`HoleQuantization`] for a palette-quantized retro look.
//! - [`LensingHolePlugin`] — screen-space gravitational lensing. A GPU-computed deflection field
//!   warps the camera's rendered view each frame. Mark your 2D camera with [`LensingHoleCamera`]
//!   and attach [`LightDeflector`] sources (lens, ring, or line shapes) to entities; an optional
//!   [`BlackHoleOverlay`] draws a photon ring, event horizon and optional [`AccretionDisc`] on top
//!   of the warp, so a hole's deflector bends only what lies behind it. A [`BackdropLens`] hole
//!   is drawn partway through the 2D pass instead, so it bends only the layers behind its Z.
//! - [`ColorQuantizationPlugin`] — nearest-palette color quantization in Oklab space with optional
//!   Bayer dithering, as a reusable material and a WGSL function library for other shaders.
//! - [`PixelationPlugin`] — world-anchored pixelation, likewise a material plus a WGSL function
//!   library.
//! - [`NebulaPlugin`] — a procedural nebula + twinkling starfield background. Attach a [`Nebula`]
//!   component to a quad; the clouds and stars are snapped to the art-pixel grid and reduced to a
//!   palette with dithering, reusing the quantization and pixelation modules above.
//! - [`PixelPlanetPlugin`] — pixel-art planets (barren, terran, gas giant; optional clouds and
//!   ring) with a caller-injected [`PlanetPalette`]. Spawn a [`PixelPlanet`]; its shader layers
//!   are added as `Mesh2d` children. Ported from Deep-Fold's PixelPlanets.
//!
//! # Feature flags
//!
//! - `render_2d` (default) — `Mesh2d` materials, the screen-space lensing pipeline, and the
//!   pixel planets.
//! - `render_3d` — `Mesh3d` variant of the black-hole material.
//! - `serde` — `Serialize`/`Deserialize` on the plain-data settings enums and the [`BlackHole`],
//!   [`BlackHoleColors`], [`BlackHoleGeometry`], [`AccretionDisc`], and [`HoleQuantization`] config
//!   types, so a game can author them straight from its own config files. The config structs use struct-level
//!   `#[serde(default, deny_unknown_fields)]`: a partial file sets only the fields it names (the
//!   rest fall back to the `Default` impls), while a misspelled field name is a parse error rather
//!   than being silently ignored.
//!
//! # License
//!
//! MIT OR Apache-2.0. The black-hole shader derives from Eric Bruneton's
//! [black_hole_shader](https://github.com/ebruneton/black_hole_shader)
//! (BSD-3-Clause, see `LICENSE-THIRD-PARTY`). The pixel planets derive from Deep-Fold's
//! [PixelPlanets](https://github.com/Deep-Fold/PixelPlanets) (MIT, see `LICENSE-THIRD-PARTY`).

#[cfg(feature = "render_2d")]
mod lensing_field;
mod material;
mod nebula;
#[cfg(feature = "render_2d")]
mod pixel_planet;
mod pixelate;
mod quantize;
mod quantize_material;

use bevy::prelude::*;
use bevy::render::extract_component::ExtractComponent;
#[cfg(feature = "render_2d")]
use bevy::transform::helper::TransformHelper;
#[cfg(feature = "render_2d")]
pub use lensing_field::{
    LensingFieldPlugin, LensingFieldSettings,
    display::LensingDisplaySystems,
    sources::{
        DeflectionShape, DeflectionSource, LightDeflectionRequest, LightDeflector,
        MAX_DEFLECTION_SOURCES, RING_EDGE_FADE,
    },
};
pub use material::{
    BLACKHOLE_FUNCTIONS_SHADER_HANDLE, BlackHoleMaterial, BlackHoleUniforms, DiscData, LensData,
    MAX_DISCS, MAX_LENSES,
};
use smallvec::SmallVec;

// Color quantization (reusable across materials).
pub use quantize::{
    COLOR_QUANTIZE_FUNCTIONS_SHADER_HANDLE, ColorQuantizationPlugin, DitherPattern,
    MAX_PALETTE_COLORS, linear_rgb_to_oklab,
};
pub use quantize_material::{ColorQuantizeMaterial, ColorQuantizeUniforms, QuantizationConfig};

// Pixelation (reusable across materials).
pub use pixelate::{
    PIXELATE_FUNCTIONS_SHADER_HANDLE, PixelateConfig, PixelateMaterial, PixelateUniforms,
    PixelationPlugin, QuantizePixelateMaterial,
};

// Layered nebula + twinkling starfield background.
pub use nebula::{
    MAX_NEBULA_LAYERS, MAX_STAR_COLORS, MAX_STAR_LAYERS, NEBULA_FUNCTIONS_SHADER_HANDLE, Nebula,
    NebulaLayer, NebulaLayerUniform, NebulaMaterial, NebulaPlugin, NebulaUniforms, StarLayer,
    StarLayerUniform,
};

// Pixel-art planets.
#[cfg(feature = "render_2d")]
pub use pixel_planet::{
    PIXEL_PLANET_FUNCTIONS_SHADER_HANDLE, PIXEL_PLANET_FUNCTIONS_WGSL, PixelPlanet,
    PixelPlanetPlugin, PixelPlanetShaderLibraryPlugin, PlanetLight, PlanetOrientation,
    PlanetPalette, PlanetSpec, PlanetSpinSystems, PlanetType,
};

pub mod prelude {
    pub use super::{
        AccretionDisc, BackdropLens, BlackHole, BlackHoleColors, BlackHoleGeometry,
        BlackHoleOverlay, BlackHolePlugin, BlackHoleQuantization, ColorQuantizationPlugin,
        ColorQuantizeMaterial, ColorQuantizeUniforms, DitherPattern, HoleQuantization,
        LensingGatherSystems, LensingHoleCamera, LensingHolePlugin, MAX_NEBULA_LAYERS,
        MAX_PALETTE_COLORS, MAX_RING_COLORS, MAX_STAR_LAYERS, Nebula, NebulaLayer, NebulaMaterial,
        NebulaPlugin, PhotonRingPattern, PixelGrid, PixelateConfig, PixelateMaterial,
        PixelationPlugin, QuantizationConfig, QuantizePixelateMaterial, RingEdge, StarLayer,
        lens_capture_extent,
    };
    #[cfg(feature = "render_2d")]
    pub use super::{
        DeflectionShape, DeflectionSource, LensingFieldPlugin, LensingFieldSettings,
        LightDeflectionRequest, LightDeflector, MAX_DEFLECTION_SOURCES, PixelPlanet,
        PixelPlanetPlugin, PlanetLight, PlanetOrientation, PlanetPalette, PlanetSpec,
        PlanetSpinSystems, PlanetType, RING_EDGE_FADE,
    };
}

// ============================================================================
// BLACK HOLE
// ============================================================================

pub struct BlackHolePlugin;

impl Plugin for BlackHolePlugin {
    fn build(&self, app: &mut App) {
        app.add_plugins(material::MaterialsPlugin);
        app.register_type::<BlackHole>();
        app.register_type::<BlackHoleColors>();
        app.register_type::<BlackHoleGeometry>();
        app.add_systems(Update, spawn_blackhole_meshes);
        #[cfg(feature = "render_2d")]
        app.add_systems(Update, update_blackhole_time_2d);
        #[cfg(feature = "render_3d")]
        app.add_systems(Update, update_blackhole_time_3d);
    }
}

/// Extra margin (as a multiplier) around the disc outer radius when sizing the
/// quad. Captures the photon ring and Gaussian falloff just past the disc edge.
const QUAD_DISC_PADDING: f32 = 1.05;

/// Computes the world-space quad coverage and the shader's centered-UV scale.
///
/// The shader is authored as if the centered UV ranges in `[-1, 1]` and the
/// visible disc edge lands at `centered = disk_outer = shadow_radius *
/// disk_outer_ratio` (typically ~0.6). The corners of that unit quad
/// (`centered = ±1`, distance up to `√2`) are wasted: never sampled by the
/// disc geometry.
///
/// We shrink the quad to fit the disc plus a small margin, and proportionally
/// expand the shader's UV mapping so the disc still appears at the same world
/// size and the rest of the shader math is unchanged.
///
/// Returns `(coverage, outer_scale)`:
///   - `coverage`: factor to multiply into the world-space quad size.
///   - `outer_scale`: replaces the `* 2.0` factor in `uv = (in.uv - 0.5) * outer_scale`.
///
/// The invariant `coverage = outer_scale / 2` keeps the visual disc size
/// identical to the unshrunk quad case.
fn quad_scale_factors(geo: &BlackHoleGeometry) -> (f32, f32) {
    let disc_extent = geo.shadow_radius * geo.disk_outer_ratio * QUAD_DISC_PADDING;
    // Don't grow the quad past its original 1.0-unit size, but allow shrinkage.
    let outer_scale = (2.0 * disc_extent).clamp(0.0, 2.0);
    let coverage = outer_scale * 0.5;
    (coverage, outer_scale)
}

/// Accretion disc color configuration for different radial zones.
#[derive(Debug, Clone, PartialEq, Reflect)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(default, deny_unknown_fields))]
#[cfg_attr(feature = "serde", reflect(Serialize, Deserialize))]
pub struct BlackHoleColors {
    /// Innermost disc: white-hot plasma near the ISCO (Inner Stable Circular Orbit).
    pub disk_inner: [f32; 4],
    /// Mid-disc: transition zone with intermediate temperature.
    pub disk_mid: [f32; 4],
    /// Outer disc: cooler material at the disc periphery.
    pub disk_outer: [f32; 4],
    /// Photon ring glow: light trapped at the photon sphere.
    pub glow: [f32; 4],
    /// Event horizon black: the color rendered inside the Schwarzschild radius.
    pub black: [f32; 4],
}

impl Default for BlackHoleColors {
    fn default() -> Self {
        Self {
            disk_inner: [1.0, 1.0, 0.8, 1.0],
            disk_mid: [1.0, 0.6, 0.2, 1.0],
            disk_outer: [0.8, 0.2, 0.1, 1.0],
            glow: [1.0, 0.9, 0.7, 1.0],
            black: [0.0, 0.0, 0.0, 1.0],
        }
    }
}

/// Geometric parameters controlling the black hole's spatial structure.
#[derive(Debug, Clone, PartialEq, Reflect)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(default, deny_unknown_fields))]
#[cfg_attr(feature = "serde", reflect(Serialize, Deserialize))]
pub struct BlackHoleGeometry {
    /// Schwarzschild radius - the event horizon boundary (normalized, 0.0-1.0).
    /// This defines the size of the black central region.
    pub shadow_radius: f32,
    /// Inner disc radius as a multiple of shadow_radius.
    /// Represents the ISCO (Innermost Stable Circular Orbit).
    /// For a Schwarzschild black hole, theoretically 3.0; visually ~1.5.
    pub disk_inner_ratio: f32,
    /// Outer disc radius as a multiple of shadow_radius.
    /// Defines the extent of the visible accretion disc.
    pub disk_outer_ratio: f32,
    /// Gaussian width of the photon ring glow effect.
    pub photon_ring_width: f32,
    /// Peak brightness of the photon ring (0.0-1.0+).
    pub photon_ring_intensity: f32,
    /// Relativistic Doppler beaming strength (0.0 = off, 1.0 = full effect).
    /// Controls how much brighter the approaching side appears.
    pub doppler_strength: f32,
    /// Accretion disc matter density multiplier.
    /// Higher values create denser, more opaque disc clouds.
    pub cloud_density: f32,
    /// Secondary lensed disc axial inner boundary as multiple of shadow_radius.
    pub axial_inner_ratio: f32,
    /// Secondary lensed disc axial outer boundary as multiple of shadow_radius.
    pub axial_outer_ratio: f32,
    /// Brightness multiplier for secondary rings.
    pub secondary_brightness: f32,
}

impl Default for BlackHoleGeometry {
    fn default() -> Self {
        Self {
            shadow_radius: 0.15,
            disk_inner_ratio: 1.5,
            disk_outer_ratio: 4.0,
            photon_ring_width: 0.003,
            photon_ring_intensity: 0.8,
            doppler_strength: 1.0,
            cloud_density: 1.0,
            axial_inner_ratio: 1.01,
            axial_outer_ratio: 1.25,
            secondary_brightness: 0.7,
        }
    }
}

/// Black hole component based on Bruneton's Schwarzschild spacetime model.
///
/// Simulates a non-rotating (Schwarzschild) black hole with:
/// - Event horizon (shadow): The boundary beyond which light cannot escape
/// - Photon sphere: Where light orbits the black hole
/// - Accretion disc: Orbiting matter heated to incandescence
/// - Gravitational lensing: Light bending around the singularity creating lensed top/bottom views
/// - Doppler beaming: Relativistic brightening of approaching matter
#[derive(Component, Debug, Clone, PartialEq, Reflect)]
#[reflect(Component)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(default, deny_unknown_fields))]
#[cfg_attr(feature = "serde", reflect(Serialize, Deserialize))]
pub struct BlackHole {
    /// Visual size in world units.
    pub size: f32,
    /// Accretion disc angular velocity (radians per second).
    pub spin: f32,
    /// Observer inclination angle in radians.
    /// 0.0 = edge-on view, π/2 = face-on view.
    pub inclination: f32,
    /// Color configuration for disc zones.
    pub colors: BlackHoleColors,
    /// Geometric parameters for the black hole structure.
    pub geometry: BlackHoleGeometry,
    /// Pixelation grid: number of cells across the quad. `0.0` disables
    /// pixelation; higher values produce chunkier blocks.
    pub pixel_grid: f32,
}

impl Default for BlackHole {
    fn default() -> Self {
        Self {
            size: 100.0,
            spin: 0.5,
            inclination: 0.3,
            colors: BlackHoleColors::default(),
            geometry: BlackHoleGeometry::default(),
            pixel_grid: 0.0,
        }
    }
}

/// Shared color quantization settings used by both `BlackHole` and `BlackHoleOverlay`.
///
/// When present, applies retro-style palette quantization with dithering.
/// The palette colors should be in linear RGB space.
#[derive(Component, Debug, Clone, PartialEq, Reflect)]
#[reflect(Component)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(default, deny_unknown_fields))]
#[cfg_attr(feature = "serde", reflect(Serialize, Deserialize))]
pub struct HoleQuantization {
    /// Color palette for quantization (max 64 colors, linear RGB)
    pub palette: Vec<[f32; 4]>,
    /// Alpha threshold below which pixels become transparent (0.0-1.0)
    pub alpha_cutoff: f32,
    /// Dither pattern: 0=none, 1=bayer4x4, 2=bayer8x8
    pub dither_pattern: u32,
    /// Minimum normalized alpha for dithering (0.0-1.0)
    pub transparency_floor: f32,
}

/// The curated settings of [`HoleQuantization::new`] with an empty palette
/// (an empty palette leaves the output unquantized).
impl Default for HoleQuantization {
    fn default() -> Self {
        Self::new(Vec::new())
    }
}

impl HoleQuantization {
    /// Create quantization settings with a palette.
    pub fn new(palette: Vec<[f32; 4]>) -> Self {
        Self {
            palette,
            alpha_cutoff: 0.03,
            dither_pattern: 1, // Bayer4x4
            transparency_floor: 0.06,
        }
    }

    /// Convert to shader uniforms.
    pub fn to_uniforms(&self) -> ColorQuantizeUniforms {
        let mut palette = [Vec4::ZERO; MAX_PALETTE_COLORS];
        let mut palette_oklab = [Vec4::ZERO; MAX_PALETTE_COLORS];
        for (i, color) in self.palette.iter().take(MAX_PALETTE_COLORS).enumerate() {
            palette[i] = Vec4::from_array(*color);
            let (l, a, b) = linear_rgb_to_oklab(color[0], color[1], color[2]);
            palette_oklab[i] = Vec4::new(l, a, b, 0.0);
        }
        ColorQuantizeUniforms {
            palette,
            palette_oklab,
            palette_size: self.palette.len().min(MAX_PALETTE_COLORS) as u32,
            alpha_cutoff: self.alpha_cutoff,
            dither_pattern: self.dither_pattern,
            transparency_floor: self.transparency_floor,
        }
    }
}

/// Type alias preserving backward compatibility with `BlackHoleQuantization`.
pub type BlackHoleQuantization = HoleQuantization;

#[derive(Component, Reflect)]
#[reflect(Component)]
struct BlackHoleMesh;

/// Shared 1×1 quad mesh used by both the black hole and lensing hole meshes.
#[derive(Resource, Reflect)]
#[reflect(Resource)]
struct HoleQuadMesh(Handle<Mesh>);

/// Returns the shared unit-quad mesh, inserting the resource on first use so a
/// single mesh handle is reused across both hole effects.
fn hole_quad_mesh(
    commands: &mut Commands,
    meshes: &mut Assets<Mesh>,
    existing: Option<&HoleQuadMesh>,
) -> Handle<Mesh> {
    if let Some(quad) = existing {
        return quad.0.clone();
    }
    let handle = meshes.add(Mesh::from(Rectangle::new(1.0, 1.0)));
    commands.insert_resource(HoleQuadMesh(handle.clone()));
    handle
}

fn spawn_blackhole_meshes(
    mut commands: Commands,
    mut materials: ResMut<Assets<BlackHoleMaterial>>,
    mut meshes: ResMut<Assets<Mesh>>,
    mut images: ResMut<Assets<Image>>,
    quad_mesh: Option<Res<HoleQuadMesh>>,
    query: Query<
        (Entity, &BlackHole, &Transform, Option<&HoleQuantization>),
        Without<BlackHoleMesh>,
    >,
) {
    if query.is_empty() {
        return;
    }
    let mesh_handle = hole_quad_mesh(&mut commands, &mut meshes, quad_mesh.as_deref());
    for (entity, blackhole, transform, quantization) in &query {
        let (coverage, outer_scale) = quad_scale_factors(&blackhole.geometry);
        let uniforms = blackhole_uniforms(blackhole, outer_scale, 0.0);

        let quantization_uniforms = quantization.map(|q| q.to_uniforms()).unwrap_or_default();

        // Bake the nearest-palette LUT so the shader's three quantization sites
        // each replace a per-pixel Oklab palette loop with a single fetch. An
        // empty palette is never sampled (the shader guards on `palette_size`),
        // so a tiny placeholder keeps the binding valid without baking the cube.
        let lut_resolution = if quantization_uniforms.palette_size == 0 {
            2
        } else {
            quantize_material::PALETTE_LUT_RESOLUTION
        };
        let palette_lut = images.add(quantization_uniforms.build_lut(lut_resolution));

        let material = materials.add(BlackHoleMaterial {
            uniforms,
            quantization: quantization_uniforms,
            palette_lut,
        });

        #[cfg(feature = "render_3d")]
        commands.entity(entity).insert((
            BlackHoleMesh,
            Mesh3d(mesh_handle.clone()),
            MeshMaterial3d(material.clone()),
            Transform {
                translation: transform.translation,
                rotation: transform.rotation,
                scale: transform.scale * blackhole.size * coverage,
            },
        ));

        #[cfg(feature = "render_2d")]
        commands.entity(entity).insert((
            BlackHoleMesh,
            Mesh2d(mesh_handle.clone()),
            MeshMaterial2d(material),
            Transform {
                translation: transform.translation,
                rotation: transform.rotation,
                scale: transform.scale * blackhole.size * coverage,
            },
        ));
    }
}

/// The shader uniforms for `blackhole` at animation `time`.
fn blackhole_uniforms(blackhole: &BlackHole, outer_scale: f32, time: f32) -> BlackHoleUniforms {
    let geo = &blackhole.geometry;
    BlackHoleUniforms {
        spin: blackhole.spin,
        inclination: blackhole.inclination,
        time,
        shadow_radius: geo.shadow_radius,
        disk_inner_ratio: geo.disk_inner_ratio,
        disk_outer_ratio: geo.disk_outer_ratio,
        photon_ring_width: geo.photon_ring_width,
        photon_ring_intensity: geo.photon_ring_intensity,
        doppler_strength: geo.doppler_strength,
        cloud_density: geo.cloud_density,
        axial_inner_ratio: geo.axial_inner_ratio,
        axial_outer_ratio: geo.axial_outer_ratio,
        secondary_brightness: geo.secondary_brightness,
        outer_scale,
        pixel_grid: blackhole.pixel_grid,
        _pad2: 0.0,
        disk_inner_color: Vec4::from_array(blackhole.colors.disk_inner),
        disk_mid_color: Vec4::from_array(blackhole.colors.disk_mid),
        disk_outer_color: Vec4::from_array(blackhole.colors.disk_outer),
        glow_color: Vec4::from_array(blackhole.colors.glow),
        black_color: Vec4::from_array(blackhole.colors.black),
    }
}

/// Packs the accretion disc of `hole` for the display pass. The disc shares
/// the overlay's normalized frame (`1.0` = `size` world units, horizon at
/// `shadow_radius`); a negative x or y scale on `transform` mirrors it.
#[cfg(feature = "render_2d")]
fn disc_data(
    hole: &BlackHoleOverlay,
    disc: &AccretionDisc,
    transform: &GlobalTransform,
    time: f32,
) -> DiscData {
    // The shared shader samples at `(uv - 0.5) * outer_scale`; with a span of
    // 2.0 a unit of `axis_scale` is one normalized overlay unit.
    const OUTER_SCALE: f32 = 2.0;
    let (scale, rotation, translation) = transform.to_scale_rotation_translation();
    let mirror = Vec2::new(scale.x.signum(), scale.y.signum());
    let outer = hole.shadow_radius * disc.outer_ratio * QUAD_DISC_PADDING;
    DiscData {
        params: BlackHoleUniforms {
            spin: disc.spin,
            inclination: disc.inclination,
            time,
            shadow_radius: hole.shadow_radius,
            disk_inner_ratio: disc.inner_ratio,
            disk_outer_ratio: disc.outer_ratio,
            photon_ring_width: hole.photon_ring_width,
            // The overlay draws the photon ring.
            photon_ring_intensity: 0.0,
            doppler_strength: disc.doppler_strength,
            cloud_density: disc.cloud_density,
            axial_inner_ratio: disc.axial_inner_ratio,
            axial_outer_ratio: disc.axial_outer_ratio,
            secondary_brightness: disc.secondary_brightness,
            outer_scale: OUTER_SCALE,
            pixel_grid: 0.0,
            _pad2: 0.0,
            disk_inner_color: Vec4::ZERO,
            disk_mid_color: Vec4::from_array(disc.mid_color),
            disk_outer_color: Vec4::from_array(disc.outer_color),
            glow_color: Vec4::ZERO,
            black_color: Vec4::from_array(hole.black_color),
        },
        center_rotation_bound: Vec4::new(
            translation.x,
            translation.y,
            rotation.to_euler(EulerRot::ZYX).0,
            outer * hole.size,
        ),
        axis_scale: (mirror * hole.size)
            .extend(hole.pixel_grid.mode())
            .extend(0.0),
    }
}

/// Wraps the animation clock to the disc's rotation period, keeping every
/// time-derived shader angle bounded however long the app runs.
///
/// The accretion disc is a rigidly rotating pattern, periodic over one
/// revolution (`rotating_phi` advances by `TAU` at rate `spin * 0.5`), so
/// `elapsed % period` renders the same frame while holding every
/// `sin`/`floor`/`fract` argument in the range where `f32` stays precise. A
/// near-zero spin has no motion, so it falls back to a large fixed window to
/// keep the value bounded.
#[cfg(any(feature = "render_2d", feature = "render_3d"))]
fn looped_time(elapsed: f64, spin: f32) -> f32 {
    let spin = spin.abs() as f64;
    let period = if spin > 1e-4 {
        2.0 * std::f64::consts::TAU / spin
    } else {
        3600.0
    };
    elapsed.rem_euclid(period) as f32
}

#[cfg(feature = "render_3d")]
fn update_blackhole_time_3d(
    time: Res<Time>,
    mut materials: ResMut<Assets<BlackHoleMaterial>>,
    query: Query<&MeshMaterial3d<BlackHoleMaterial>>,
) {
    let elapsed = time.elapsed_secs_f64();

    for material_handle in &query {
        if let Some(mut material) = materials.get_mut(&material_handle.0) {
            material.uniforms.time = looped_time(elapsed, material.uniforms.spin);
        }
    }
}

#[cfg(feature = "render_2d")]
fn update_blackhole_time_2d(
    time: Res<Time>,
    mut materials: ResMut<Assets<BlackHoleMaterial>>,
    query: Query<&MeshMaterial2d<BlackHoleMaterial>>,
) {
    let elapsed = time.elapsed_secs_f64();

    for material_handle in &query {
        if let Some(mut material) = materials.get_mut(&material_handle.0) {
            material.uniforms.time = looped_time(elapsed, material.uniforms.spin);
        }
    }
}

// ============================================================================
// LENSING HOLE
// ============================================================================

pub struct LensingHolePlugin;

impl Plugin for LensingHolePlugin {
    fn build(&self, app: &mut App) {
        app.add_plugins(material::MaterialsPlugin);
        #[cfg(feature = "render_2d")]
        app.add_plugins(LensingFieldPlugin);
        app.register_type::<BlackHoleOverlay>();
        app.register_type::<AccretionDisc>();
        app.register_type::<LensingHoleCamera>();
        app.register_type::<BackdropLens>();
        // `drive_lensing` seeds the deflection-source array with the black-hole
        // `Lens` sources; `pack_deflection_sources` appends the generic shapes
        // (components + one-shot requests) after it.
        #[cfg(feature = "render_2d")]
        app.add_systems(
            Update,
            (
                drive_lensing,
                lensing_field::sources::pack_deflection_sources,
            )
                .chain()
                .in_set(LensingGatherSystems),
        );
        #[cfg(not(feature = "render_2d"))]
        app.add_systems(Update, drive_lensing.in_set(LensingGatherSystems));
    }
}

/// The `Update` systems that read where the [`LensingHoleCamera`], every
/// [`BlackHoleOverlay`] and every [`LightDeflector`] are this frame.
///
/// They compute each placement from the `Transform`s, so the lenses land where
/// this frame's camera sees them. Order this set after every system that moves
/// the camera or a lens (follow, shake, parallax), or a lens is drawn where the
/// previous frame left it.
#[derive(SystemSet, Debug, Clone, PartialEq, Eq, Hash)]
pub struct LensingGatherSystems;

/// Marker for the orthographic camera the lensing display renders against.
///
/// Add this to the 2D camera whose view the player sees. The deflection field
/// and the full-screen display pass read its projection and transform to map
/// world positions into the viewport, so callers only need to place the
/// black-hole entities in the world.
#[derive(Component, Debug, Clone, Copy, Reflect, Default, ExtractComponent)]
#[reflect(Component)]
pub struct LensingHoleCamera;

/// Puts a lens behind the scene: a [`BlackHoleOverlay`] and `Lens`
/// [`LightDeflector`] on the same entity bend only what is drawn at or behind
/// the entity's own Z, and everything in front of it covers the hole unbent.
///
/// The lensing pass draws such a hole before the 2D opaque pass, over the
/// transparent layers at or behind its Z; opaque and alpha-masked items and the
/// transparent layers in front of it are drawn over the hole. It bends by its
/// `Lens` shape directly rather than through the simulated field. It therefore
/// follows the hole without lag but carries none of the field's history: no
/// wake, no ripples. Fixed at spawn: the backdrop and the scene are separate
/// passes. With several in view, the frontmost one's Z cuts the scene for all.
#[derive(Component, Debug, Clone, Copy, Reflect, Default)]
#[reflect(Component)]
pub struct BackdropLens;

/// Visual photon-sphere and event-horizon hole rendered around a world point.
///
/// Draws the photon-ring glow and the solid black event-horizon disc over the
/// lit scene (the full-screen display pass), in world units around `size`. It
/// supplies the *appearance* only — the gravitational deflection that warps the
/// surrounding scene is a separate [`LightDeflector`] (a `Lens` shape) on the
/// same entity. The effect tracks the camera's translation, zoom, and rotation
/// implicitly, because the display pass works in world space.
#[derive(Component, Debug, Clone, Reflect)]
#[reflect(Component)]
pub struct BlackHoleOverlay {
    /// Event-horizon radius as a fraction of the visible halo (`size`).
    pub shadow_radius: f32,
    /// Visible halo radius, in world units (0 = invisible). Animated by the CPU.
    pub size: f32,
    /// Gaussian width of the photon ring glow.
    pub photon_ring_width: f32,
    /// Peak brightness of the photon ring.
    pub photon_ring_intensity: f32,
    /// Photon ring color (linear RGBA).
    pub photon_ring_color: [f32; 4],
    /// Event horizon color (linear RGBA).
    pub black_color: [f32; 4],
    /// Scatters several colors over the photon ring in place of
    /// `photon_ring_color`; `None` draws the ring in that one color.
    pub photon_ring_pattern: Option<PhotonRingPattern>,
    /// Background texture sampled by the lens. In game use, set this to the
    /// scene-capture image handle so the hole distorts the actual world.
    pub background: Option<Handle<Image>>,
    /// World-space center of the square scene-capture canvas (the camera's world
    /// position). Computed each frame by `sync_lensing_hole_to_camera`.
    pub canvas_center: Vec2,
    /// World-space side lengths of the square scene-capture canvas (the viewport
    /// diagonal). Computed each frame; see [`lens_capture_extent`].
    pub canvas_extent: Vec2,
    /// Accretion disc drawn over the horizon and ring; `None` draws none. Like
    /// the rest of the overlay it is drawn after the warp, so a
    /// [`LightDeflector`] on the hole bends only what lies behind it.
    pub disc: Option<AccretionDisc>,
    /// The art-pixel grid the horizon, ring and disc snap to.
    pub pixel_grid: PixelGrid,
}

/// The art-pixel grid a [`BlackHoleOverlay`] snaps to. Its ring pattern turns
/// with the hole on either grid.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Reflect)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum PixelGrid {
    /// Square blocks of screen pixels anchored on the hole's center: the
    /// pixels stay upright whatever the hole's or the camera's rotation.
    #[default]
    Screen,
    /// The hole's own art pixels, turned with its z-rotation, each screen
    /// pixel taking the art pixel its center falls in.
    Hole,
}

impl PixelGrid {
    /// The shader's grid mode.
    fn mode(self) -> f32 {
        match self {
            Self::Screen => 0.0,
            Self::Hole => 1.0,
        }
    }
}

impl Default for BlackHoleOverlay {
    fn default() -> Self {
        Self {
            shadow_radius: 0.12,
            size: 0.0,
            photon_ring_width: 0.02,
            photon_ring_intensity: 1.2,
            photon_ring_color: [0.6, 0.8, 1.0, 1.0],
            black_color: [0.0, 0.0, 0.0, 1.0],
            photon_ring_pattern: None,
            background: None,
            canvas_center: Vec2::ZERO,
            canvas_extent: Vec2::ONE,
            disc: None,
            pixel_grid: PixelGrid::Screen,
        }
    }
}

/// Accretion disc of a [`BlackHoleOverlay`]: the [`BlackHole`] material's disc,
/// with its painted-in lensed arcs, drawn in the overlay's frame.
///
/// Radii are multiples of the overlay's `shadow_radius`; the disc mirrors with
/// a negative scale on the hole's transform. The display pass draws up to
/// [`MAX_DISCS`] discs, quantized with the pass's palette.
#[derive(Debug, Clone, PartialEq, Reflect)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(default, deny_unknown_fields))]
#[cfg_attr(feature = "serde", reflect(Serialize, Deserialize))]
pub struct AccretionDisc {
    /// Angular velocity in radians per second.
    pub spin: f32,
    /// Observer inclination in radians: 0.0 = edge-on, π/2 = face-on.
    pub inclination: f32,
    /// Inner edge (ISCO) as a multiple of the shadow radius.
    pub inner_ratio: f32,
    /// Outer edge as a multiple of the shadow radius.
    pub outer_ratio: f32,
    /// Brightness asymmetry between approaching and receding sides (0.0-1.0).
    pub doppler_strength: f32,
    /// Matter density multiplier; higher draws denser clouds.
    pub cloud_density: f32,
    /// Inner edge of the lensed arc over the horizon, as a multiple of the shadow radius.
    pub axial_inner_ratio: f32,
    /// Outer edge of the lensed arc over the horizon, as a multiple of the shadow radius.
    pub axial_outer_ratio: f32,
    /// Brightness multiplier for the secondary lensed images.
    pub secondary_brightness: f32,
    /// Mid-disc color (linear RGBA).
    pub mid_color: [f32; 4],
    /// Outer-disc color (linear RGBA).
    pub outer_color: [f32; 4],
}

impl Default for AccretionDisc {
    fn default() -> Self {
        let geometry = BlackHoleGeometry::default();
        let colors = BlackHoleColors::default();
        let hole = BlackHole::default();
        Self {
            spin: hole.spin,
            inclination: hole.inclination,
            inner_ratio: geometry.disk_inner_ratio,
            outer_ratio: geometry.disk_outer_ratio,
            doppler_strength: geometry.doppler_strength,
            cloud_density: geometry.cloud_density,
            axial_inner_ratio: geometry.axial_inner_ratio,
            axial_outer_ratio: geometry.axial_outer_ratio,
            secondary_brightness: geometry.secondary_brightness,
            mid_color: colors.disk_mid,
            outer_color: colors.disk_outer,
        }
    }
}

/// Maximum photon-ring colors a [`PhotonRingPattern`] uploads to the shader.
pub const MAX_RING_COLORS: usize = 4;

/// Multi-color photon ring for a [`BlackHoleOverlay`], picked per art-pixel
/// cell.
///
/// Rows of cells running along the ring share one color over `streak_length`
/// cells, so the ring reads as streaks; a `scatter` fraction of cells instead
/// picks its own color, breaking the streaks into a checkered speckle. `edge`
/// decides how the fading glow meets the scene. The pattern rides with the
/// hole's rotation. [`RingEdge::Bands`] lays the colors out as concentric
/// bands instead, ignoring the streaks and scatter. Colors past
/// [`MAX_RING_COLORS`] are dropped, and an empty list falls back to the
/// overlay's additive `photon_ring_color` glow.
#[derive(Debug, Clone, PartialEq, Reflect)]
pub struct PhotonRingPattern {
    /// Ring colors (linear RGBA), each picked equally often.
    pub colors: SmallVec<[[f32; 4]; MAX_RING_COLORS]>,
    /// Streak length along the ring, in art pixels (at least one).
    pub streak_length: f32,
    /// Fraction of cells (`0.0..=1.0`) that ignore their streak's color.
    pub scatter: f32,
    /// Varies the pattern without changing its statistics.
    pub seed: u32,
    /// How the ring's outer bound turns into opaque cells.
    pub edge: RingEdge,
    /// How often each cell re-rolls its random choices (scatter color, edge
    /// dither, band jitter), in changes per second. Every cell runs on its own
    /// phase, so the ring twinkles without any cell outpacing this rate.
    /// `0.0` keeps the pattern still.
    pub shimmer_hz: f32,
    /// Speed the streaks travel along the ring, in art pixels per second.
    /// Negative runs the other way.
    pub drift: f32,
}

impl Default for PhotonRingPattern {
    fn default() -> Self {
        Self {
            colors: SmallVec::new(),
            streak_length: 4.0,
            scatter: 0.3,
            seed: 0,
            edge: RingEdge::default(),
            shimmer_hz: 0.0,
            drift: 0.0,
        }
    }
}

/// How a [`PhotonRingPattern`]'s fading glow is drawn over the scene. The
/// glow's strength at a cell, clamped to `0.0..=1.0`, is its coverage.
#[derive(Debug, Clone, Copy, PartialEq, Reflect)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum RingEdge {
    /// Opaque where the coverage beats the ordered-dither threshold, so the
    /// edge thins out into a dither. `DitherPattern::None` thresholds every
    /// cell at one half.
    Dither(DitherPattern),
    /// Opaque where the coverage reaches this threshold: a hard edge.
    Cutoff(f32),
    /// Blended over the scene with the coverage as opacity.
    Gradient,
    /// Added onto the scene, scaled by the glow's strength.
    Additive,
    /// An opaque rim of solid concentric bands in place of the glow and its
    /// streaks: `width` art pixels from the event horizon outward, one equal
    /// band per color, the first innermost. Each art pixel moves its band
    /// boundaries by its own random offset of up to half `jitter` bands either
    /// way, so neighbouring colors mix and the outer edge frays (`0.0` draws
    /// crisp bands). The offsets ride with the hole; a hole that changes size
    /// moves its pixels across them. The overlay's `size` must reach past the
    /// horizon by the whole rim.
    Bands {
        /// Rim width in art pixels.
        width: f32,
        /// How far band boundaries wander, in bands.
        jitter: f32,
    },
}

impl Default for RingEdge {
    fn default() -> Self {
        Self::Dither(DitherPattern::Bayer4x4)
    }
}

impl RingEdge {
    /// Packs the edge for [`LensData::ring_edge`]: `x` = mode (`0` dither,
    /// `1` cutoff, `2` gradient, `3` additive, `4` bands), `y` = dither
    /// pattern or band jitter, `z` = cutoff threshold or rim width.
    pub fn pack(self) -> Vec4 {
        match self {
            Self::Dither(pattern) => Vec4::new(0.0, pattern.as_u32() as f32, 0.0, 0.0),
            Self::Cutoff(threshold) => Vec4::new(1.0, 0.0, threshold.clamp(0.0, 1.0), 0.0),
            Self::Gradient => Vec4::new(2.0, 0.0, 0.0, 0.0),
            Self::Additive => Vec4::new(3.0, 0.0, 0.0, 0.0),
            Self::Bands { width, jitter } => Vec4::new(4.0, jitter.max(0.0), width.max(0.0), 0.0),
        }
    }
}

impl PhotonRingPattern {
    /// Packs the pattern for [`LensData`]: the color slots,
    /// `(color count, streak length, scatter, seed)`, and the packed `edge`.
    pub fn pack(&self) -> ([Vec4; MAX_RING_COLORS], Vec4, Vec4) {
        let mut colors = [Vec4::ZERO; MAX_RING_COLORS];
        let count = self.colors.len().min(MAX_RING_COLORS);
        for (slot, color) in colors.iter_mut().zip(&self.colors) {
            *slot = Vec4::from_array(*color);
        }
        let params = Vec4::new(
            count as f32,
            self.streak_length.max(1.0),
            self.scatter.clamp(0.0, 1.0),
            self.seed as f32,
        );
        (colors, params, self.edge.pack())
    }

    /// Packs the animation for [`LensData::ring_motion`] at `elapsed` seconds:
    /// `(clock, shimmer rate, drift, 0)`. The clock wraps at
    /// [`RING_CLOCK_PERIOD_SECS`] to stay precise in `f32`.
    pub fn motion(&self, elapsed: f64) -> Vec4 {
        let clock = elapsed.rem_euclid(RING_CLOCK_PERIOD_SECS) as f32;
        Vec4::new(clock, self.shimmer_hz.max(0.0), self.drift, 0.0)
    }
}

/// Period the photon-ring animation clock wraps at, in seconds.
pub const RING_CLOCK_PERIOD_SECS: f64 = 3600.0;

/// World-space side length of the square scene-capture canvas for a viewport of
/// the given world size. The canvas is axis-aligned and must cover the viewport
/// at every camera rotation, so it spans the viewport diagonal on both axes.
///
/// The scene-capture camera must be sized to the same square (centered on the
/// camera, no rotation) so the canvas the lens samples matches what was rendered.
pub fn lens_capture_extent(viewport_world_size: Vec2) -> Vec2 {
    Vec2::splat(viewport_world_size.length())
}

/// One pass's visible holes: the photon-ring / event-horizon lenses, weighted
/// for the [`MAX_LENSES`] cap, and the accretion discs.
#[cfg(feature = "render_2d")]
#[derive(Default)]
struct LensGather {
    survivors: Vec<(f32, LensData)>,
    discs: Vec<DiscData>,
}

#[cfg(feature = "render_2d")]
impl LensGather {
    /// Adds `hole`, placed by `gt`, with its disc spun to `elapsed` seconds.
    fn push(&mut self, hole: &BlackHoleOverlay, gt: &GlobalTransform, elapsed: f64) {
        if let Some(disc) = &hole.disc {
            if self.discs.len() < MAX_DISCS {
                self.discs
                    .push(disc_data(hole, disc, gt, looped_time(elapsed, disc.spin)));
            } else {
                warn_once!(
                    "more than {MAX_DISCS} accretion discs in one lens pass; drawing the first {MAX_DISCS}"
                );
            }
        }

        let center = gt.translation().truncate();
        // Z-rotation of the hole entity: turns the photon ring pattern, and
        // the pixel grid when it is the hole's own.
        let rotation = gt.rotation().to_euler(EulerRot::ZYX).0;
        let (ring_colors, ring_pattern, ring_edge) = hole.photon_ring_pattern.as_ref().map_or(
            ([Vec4::ZERO; MAX_RING_COLORS], Vec4::ZERO, Vec4::ZERO),
            PhotonRingPattern::pack,
        );
        let ring_motion = hole
            .photon_ring_pattern
            .as_ref()
            .map_or(Vec4::ZERO, |pattern| pattern.motion(elapsed));

        // Larger, brighter holes win a slot first when the cap is exceeded.
        let influence = hole.size * hole.photon_ring_intensity;
        self.survivors.push((
            influence,
            LensData {
                center_size_shadow: Vec4::new(center.x, center.y, hole.size, hole.shadow_radius),
                // The deflection comes from the entity's `LightDeflector`, not
                // from this row.
                strength_ring: Vec4::new(
                    hole.pixel_grid.mode(),
                    hole.photon_ring_width,
                    hole.photon_ring_intensity,
                    rotation,
                ),
                photon_ring_color: Vec4::from_array(hole.photon_ring_color),
                black_color: Vec4::from_array(hole.black_color),
                ring_colors,
                ring_pattern,
                ring_edge,
                ring_motion,
            },
        ));
    }

    /// The lenses, the most influential first when capped to [`MAX_LENSES`],
    /// and the discs.
    fn finish(mut self) -> (Vec<LensData>, Vec<DiscData>) {
        if self.survivors.len() > MAX_LENSES {
            self.survivors.sort_by(|a, b| b.0.total_cmp(&a.0));
            self.survivors.truncate(MAX_LENSES);
        }
        let lenses = self.survivors.into_iter().map(|(_, lens)| lens).collect();
        (lenses, self.discs)
    }
}

/// Gathers every visible [`BlackHoleOverlay`] into the visual lens array — the
/// photon-ring / event-horizon discs the display pass draws — and computes the
/// canvas geometry the field is sampled over.
///
/// It reads the [`LensingHoleCamera`]'s orthographic projection to derive the
/// canvas center (the camera position) and the square canvas extent (the
/// viewport diagonal, see [`lens_capture_extent`]). The deflection that warps
/// the scene is gathered separately from [`LightDeflector`] sources by
/// `pack_deflection_sources`; this only feeds the display pass.
///
/// To keep the per-fragment loop cheap with many overlays, the active set is
/// culled on the CPU: overlays with negligible size are dropped, and those whose
/// halo AABB does not intersect the canvas square are frustum-culled. Survivors
/// are sorted by influence and capped to [`MAX_LENSES`], then written into
/// `LensingFieldExtractSource` for extraction to the render world. A
/// [`BackdropLens`] goes to the backdrop set instead, whose cut its Z raises.
#[cfg(feature = "render_2d")]
fn drive_lensing(
    q_camera: Query<(Entity, &Projection), With<LensingHoleCamera>>,
    q_holes: Query<(
        Entity,
        &BlackHoleOverlay,
        Option<&HoleQuantization>,
        Has<BackdropLens>,
    )>,
    transforms: TransformHelper,
    time: Res<Time>,
    field_settings: Option<Res<lensing_field::LensingFieldSettings>>,
    mut field_source: Option<ResMut<lensing_field::extract::LensingFieldExtractSource>>,
    mut images: ResMut<Assets<Image>>,
    // Cached (palette key, LUT handle). The strong handle keeps the baked image
    // alive; it is rebuilt only when the ring palette changes.
    mut lut_cache: Local<Option<(u64, Handle<Image>)>>,
) {
    let Ok((camera, Projection::Orthographic(ortho))) = q_camera.single() else {
        return;
    };
    let camera_gt = match transforms.compute_global_transform(camera) {
        Ok(gt) => gt,
        Err(err) => {
            error!("lensing camera {camera}: {err}");
            return;
        }
    };

    let canvas_center = camera_gt.translation().truncate();
    let canvas_extent = lens_capture_extent(ortho.area.size());

    // Canvas AABB for frustum culling. A lens contributes only if its halo
    // (`center ± size`) overlaps this square.
    let half = canvas_extent * 0.5;
    let canvas_min = canvas_center - half;
    let canvas_max = canvas_center + half;

    // The photon ring / shadow edge can be palette-quantized; the first lens
    // carrying a `HoleQuantization` provides the palette for the whole pass.
    let mut quantization: Option<ColorQuantizeUniforms> = None;
    let elapsed = time.elapsed_secs_f64();
    // Holes drawn over the whole scene, and backdrop holes drawn behind it.
    let mut scene = LensGather::default();
    let mut backdrop = LensGather::default();
    let mut backdrop_cut: Option<f32> = None;

    for (entity, hole, quant, behind) in &q_holes {
        if hole.size <= 1e-3 {
            continue;
        }
        let gt = match transforms.compute_global_transform(entity) {
            Ok(gt) => gt,
            Err(err) => {
                error!("black hole {entity}: {err}");
                continue;
            }
        };
        let center = gt.translation().truncate();
        // Halo AABB vs canvas AABB.
        if center.x + hole.size < canvas_min.x
            || center.x - hole.size > canvas_max.x
            || center.y + hole.size < canvas_min.y
            || center.y - hole.size > canvas_max.y
        {
            continue;
        }

        if quantization.is_none()
            && let Some(q) = quant
        {
            quantization = Some(q.to_uniforms());
        }

        if behind {
            let z = gt.translation().z;
            backdrop_cut = Some(backdrop_cut.map_or(z, |cut| cut.max(z)));
            backdrop.push(hole, &gt, elapsed);
        } else {
            scene.push(hole, &gt, elapsed);
        }
    }

    let (scene_lenses, scene_discs) = scene.finish();
    let (backdrop_lenses, backdrop_discs) = backdrop.finish();

    // Feed the visual lens array, canvas geometry, and ring palette into the
    // extract source for the display pass. The deflection field itself is driven
    // separately from `LightDeflector` sources by `pack_deflection_sources`.
    if let Some(ref mut source) = field_source {
        let quant = quantization.unwrap_or_default();

        // Rebuild the baked nearest-palette LUT only when the palette changes.
        // An empty palette is never sampled (the display shader guards on
        // `palette_size == 0`), so a tiny placeholder avoids baking the full cube.
        let key = quant.palette_key();
        let lut_handle = match lut_cache.as_ref() {
            Some((cached_key, handle)) if *cached_key == key => handle.clone(),
            _ => {
                let resolution = if quant.palette_size == 0 {
                    2
                } else {
                    quantize_material::PALETTE_LUT_RESOLUTION
                };
                let handle = images.add(quant.build_lut(resolution));
                *lut_cache = Some((key, handle.clone()));
                handle
            }
        };

        lensing_field::extract::update_lensing_field_source(
            source,
            field_settings
                .as_deref()
                .unwrap_or(&lensing_field::LensingFieldSettings::default()),
            &scene_lenses,
            &scene_discs,
            lensing_field::extract::BackdropLensing {
                cut_z: backdrop_cut,
                lenses: backdrop_lenses
                    .into_iter()
                    .map(|lens| lens.snapped_to(&quant))
                    .collect(),
                discs: backdrop_discs,
                sources: Vec::new(),
            },
            quant,
            lut_handle,
        );
    }
}

#[cfg(not(feature = "render_2d"))]
fn drive_lensing() {}

#[cfg(test)]
mod photon_ring_pattern_tests {
    use super::*;

    #[test]
    fn pack_keeps_the_first_colors_up_to_the_cap() {
        let colors: SmallVec<[[f32; 4]; MAX_RING_COLORS]> = (0..MAX_RING_COLORS + 2)
            .map(|i| [i as f32, 0.0, 0.0, 1.0])
            .collect();
        let pattern = PhotonRingPattern {
            colors: colors.clone(),
            ..default()
        };
        let (packed, params, _) = pattern.pack();
        assert_eq!(params.x, MAX_RING_COLORS as f32);
        for (slot, color) in packed.iter().zip(&colors) {
            assert_eq!(*slot, Vec4::from_array(*color));
        }
    }

    #[test]
    fn pack_clamps_streak_and_scatter_into_their_ranges() {
        let pattern = PhotonRingPattern {
            colors: SmallVec::from_slice(&[[1.0; 4]]),
            streak_length: 0.0,
            scatter: 2.0,
            seed: 7,
            ..default()
        };
        let (_, params, _) = pattern.pack();
        assert_eq!(params.y, 1.0);
        assert_eq!(params.z, 1.0);
        assert_eq!(params.w, 7.0);
    }

    #[test]
    fn motion_wraps_its_clock_and_never_shimmers_backwards() {
        let pattern = PhotonRingPattern {
            shimmer_hz: -3.0,
            drift: -2.0,
            ..default()
        };
        let elapsed = RING_CLOCK_PERIOD_SECS + 1.5;
        let motion = pattern.motion(elapsed);
        assert_eq!(motion.x, 1.5);
        assert_eq!(motion.y, 0.0);
        assert_eq!(motion.z, pattern.drift);
    }

    #[test]
    fn a_default_pattern_holds_still() {
        let motion = PhotonRingPattern::default().motion(12.0);
        assert_eq!((motion.y, motion.z), (0.0, 0.0));
    }

    #[test]
    fn cutoff_edge_clamps_its_threshold() {
        assert_eq!(RingEdge::Cutoff(1.5).pack(), Vec4::new(1.0, 0.0, 1.0, 0.0));
    }

    #[test]
    fn bands_edge_packs_jitter_and_width_floored_at_zero() {
        let packed = RingEdge::Bands {
            width: 2.0,
            jitter: 0.5,
        }
        .pack();
        assert_eq!(packed, Vec4::new(4.0, 0.5, 2.0, 0.0));
        let negative = RingEdge::Bands {
            width: -1.0,
            jitter: -1.0,
        }
        .pack();
        assert_eq!(negative, Vec4::new(4.0, 0.0, 0.0, 0.0));
    }

    #[test]
    fn dither_edge_packs_its_pattern() {
        let packed = RingEdge::Dither(DitherPattern::Bayer8x8).pack();
        assert_eq!(packed.x, 0.0);
        assert_eq!(packed.y, DitherPattern::Bayer8x8.as_u32() as f32);
    }

    #[test]
    fn empty_pattern_packs_zero_colors() {
        let (_, params, _) = PhotonRingPattern::default().pack();
        assert_eq!(params.x, 0.0);
    }
}

#[cfg(all(test, any(feature = "render_2d", feature = "render_3d")))]
mod looped_time_tests {
    use super::looped_time;

    const SPIN: f32 = 1.2;
    // One disc revolution: `rotating_phi` advances by TAU at rate `spin * 0.5`.
    const PERIOD: f64 = 2.0 * std::f64::consts::TAU / SPIN as f64;

    #[test]
    fn stays_within_one_period() {
        // Even a decade of uptime maps into `[0, period)`, so the shader's
        // time-derived angles never grow past where `f32` precision holds.
        for &elapsed in &[0.0, 5.0, PERIOD, 1_000.0, 3.15e8] {
            let t = looped_time(elapsed, SPIN);
            assert!(
                (0.0..PERIOD as f32).contains(&t),
                "elapsed {elapsed}: {t} out of [0, {PERIOD})"
            );
        }
    }

    #[test]
    fn is_seamless_across_the_wrap() {
        // The fed value is periodic with the disc's own rotation period, so the
        // instant the clock wraps renders the same frame — no visible seam. The
        // shader is periodic over that period, so equal inputs mean equal frames.
        for rev in 1..=10_000 {
            let base = 0.37;
            let wrapped = looped_time(base + rev as f64 * PERIOD, SPIN);
            assert!(
                (wrapped - looped_time(base, SPIN)).abs() < 1e-2,
                "revolution {rev} drifted from the seam"
            );
        }
    }

    #[test]
    fn frozen_disc_is_bounded() {
        // A near-zero spin has no animation; the clock still must not run away.
        let t = looped_time(9.9e8, 0.0);
        assert!(t.is_finite() && (0.0..3600.0).contains(&t));
    }
}

#[cfg(all(test, feature = "render_2d"))]
mod lensing_gather_tests {
    use super::*;
    use bevy::transform::TransformPlugin;
    use lensing_field::extract::LensingFieldExtractSource;

    /// How far the camera and the hole's parent move every frame before the gather.
    const STEP: Vec2 = Vec2::new(30.0, -20.0);
    /// The hole's offset from its parent.
    const HOLE_OFFSET: Vec2 = Vec2::new(40.0, 10.0);

    #[derive(Component)]
    struct Mover;

    #[test]
    fn pixel_grid_reaches_lens_and_disc() {
        for grid in [PixelGrid::Screen, PixelGrid::Hole] {
            let hole = BlackHoleOverlay {
                size: 1.0,
                disc: Some(AccretionDisc::default()),
                pixel_grid: grid,
                ..default()
            };
            let mut gather = LensGather::default();
            gather.push(&hole, &GlobalTransform::default(), 0.0);
            let (lenses, discs) = gather.finish();
            assert_eq!(lenses[0].strength_ring.x, grid.mode());
            assert_eq!(discs[0].axis_scale.z, grid.mode());
        }
        assert_ne!(PixelGrid::Screen.mode(), PixelGrid::Hole.mode());
    }

    fn move_before_gather(mut q_movers: Query<&mut Transform, With<Mover>>) {
        for mut transform in &mut q_movers {
            transform.translation += STEP.extend(0.0);
        }
    }

    /// The gather systems, with a camera and a parented hole that move in `Update` before them.
    struct GatherTestPlugin;

    impl Plugin for GatherTestPlugin {
        fn build(&self, app: &mut App) {
            app.add_plugins((MinimalPlugins, TransformPlugin));
            app.init_resource::<Assets<Image>>();
            app.init_resource::<LensingFieldExtractSource>();
            app.add_message::<LightDeflectionRequest>();
            app.add_systems(
                Update,
                (
                    drive_lensing,
                    lensing_field::sources::pack_deflection_sources,
                )
                    .chain()
                    .in_set(LensingGatherSystems),
            );
            app.add_systems(Update, move_before_gather.before(LensingGatherSystems));

            app.world_mut().spawn((
                Mover,
                LensingHoleCamera,
                Projection::Orthographic(OrthographicProjection {
                    area: Rect::from_center_size(Vec2::ZERO, Vec2::splat(400.0)),
                    ..OrthographicProjection::default_2d()
                }),
                Transform::default(),
            ));
            let parent = app.world_mut().spawn((Mover, Transform::default())).id();
            app.world_mut().spawn((
                BlackHoleOverlay {
                    size: 10.0,
                    ..default()
                },
                LightDeflector {
                    shape: DeflectionShape::Lens {
                        center: Vec2::ZERO,
                        size: 10.0,
                        inner_radius: 0.1,
                    },
                    strength: 1.0,
                },
                Transform::from_translation(HOLE_OFFSET.extend(0.0)),
                ChildOf(parent),
            ));
        }
    }

    #[test]
    fn lenses_are_gathered_where_this_frame_moved_them() {
        let mut app = App::new();
        app.add_plugins(GatherTestPlugin);
        for frame in 1..=3 {
            app.update();
            let moved = STEP * frame as f32;
            let source = app.world().resource::<LensingFieldExtractSource>();
            assert_eq!(source.lens_count, 1, "frame {frame}");
            assert_eq!(
                source.lens_center_size_shadow[0].xy(),
                moved + HOLE_OFFSET,
                "frame {frame}"
            );
            assert_eq!(source.source_count, 1, "frame {frame}");
            assert_eq!(
                source.sources[0].geom_a.xy(),
                moved + HOLE_OFFSET,
                "frame {frame}"
            );
        }
    }
}
