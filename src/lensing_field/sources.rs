// Generic shaped deflection sources for the lensing velocity field.
//
// The inject pass (`lensing_field_inject.wgsl`) loops over an array of
// shape-tagged [`DeflectionSource`]s and sums each one's force into the
// velocity field. A gravitational lens is one shape (`Lens`); expanding
// explosion rings and directional shoves are others (`Ring`, `Line`). Every
// source contributes deflection only — the photon-ring / event-horizon disc is
// drawn solely from the visual `LensData[]` array (see `lensing_display.wgsl`),
// which this module does not touch. A `Lens` therefore needs no visual at all,
// and one that has a visual sizes it independently of its reach.
//
// Authoring is in world units via [`DeflectionShape`]. Gameplay injects sources
// two ways: a persistent [`LightDeflector`] component (transformed by the
// entity's `GlobalTransform` each frame), or a one-shot [`LightDeflectionRequest`]
// message resolved to world space by the caller. [`pack_deflection_sources`]
// gathers both, AABB-culls them against the lens canvas, and appends them to the
// field's source array after the black-hole `Lens` sources.

use bevy::prelude::*;
use bevy::render::render_resource::ShaderType;
use bevy::transform::helper::TransformHelper;

use crate::lensing_field::extract::{LensingFieldExtractSource, MAX_BACKDROP_SOURCES};
use crate::{BackdropLens, LensingHoleCamera};

/// Strength magnitude below which a deflection source is skipped during the
/// gather. A resting `PulseValue`-driven deflector sits at zero between
/// pulses and contributes no force; dropping it frees a slot in the capped
/// source array (and lets the display pass idle when nothing is deflecting).
const MIN_DEFLECTION_STRENGTH: f32 = 1e-4;

/// Maximum number of deflection sources injected into the field in one frame.
///
/// The CPU gather appends sources up to this cap and `warn!`s on any drop, so a
/// full array never silently reads as complete coverage. At 48 B/source this is
/// a ~3 KB uniform array, well under the UBO size limit. To raise it past the
/// point where a fixed-size UBO array is comfortable, switch the binding to
/// `var<storage, read>` and drop the fixed array size — no shader logic changes.
pub const MAX_DEFLECTION_SOURCES: usize = 64;

/// Shape tag stored in `DeflectionSource::tag_strength.x`. Matches the `switch`
/// cases in `lensing_field_inject.wgsl`.
pub const TAG_LENS: f32 = 0.0;
/// Shape tag for an annular-sector outward push. See [`DeflectionShape::Ring`].
pub const TAG_RING: f32 = 1.0;
/// Shape tag for a directional band push. See [`DeflectionShape::Line`].
pub const TAG_LINE: f32 = 2.0;

/// Share of a [`DeflectionShape::Ring`]'s extent each of its edges eases
/// across — a fraction of `thickness` radially and of `arc` angularly.
/// Mirrors `RING_EDGE_FADE` in `lensing_field_inject.wgsl`; the two must stay
/// in step.
pub const RING_EDGE_FADE: f32 = 0.45;

/// One shape-tagged deflection source, packed for the inject shader's uniform
/// array. Three 16-byte rows (48 B); the shader reads `tag_strength.x` to
/// dispatch on shape and unpacks the geometry rows per shape.
#[derive(ShaderType, Clone, Copy, Default, Debug, PartialEq)]
pub struct DeflectionSource {
    /// `x` = shape tag (`TAG_LENS` / `TAG_RING` / `TAG_LINE`),
    /// `y` = strength, `zw` reserved.
    pub tag_strength: Vec4,
    /// Geometry row 0. Layout depends on the shape tag:
    /// - Lens: `(center.xy, size, unused)`
    /// - Ring: `(center.xy, inner_radius, thickness)`
    /// - Line: `(center.xy, half_length, thickness)`
    pub geom_a: Vec4,
    /// Geometry row 1. Layout depends on the shape tag:
    /// - Lens: `(inner_radius, 0, 0, 0)`
    /// - Ring: `(start_angle, arc, 0, 0)`
    /// - Line: `(rotation, 0, 0, 0)`
    pub geom_b: Vec4,
}

/// CPU-side authoring shape for a deflection source, in world units.
///
/// Author the local shape on a [`LightDeflector`] component or in a
/// [`LightDeflectionRequest`] message; [`DeflectionShape::pack`] lays it out for
/// the inject shader.
#[derive(Component, Reflect, Clone, Copy, Debug, PartialEq)]
#[reflect(Component)]
pub enum DeflectionShape {
    /// Radial outward deflection falling monotonically from an inner radius to
    /// the rim — the gravitational-lens source.
    ///
    /// Two radii bound it:
    ///
    /// - `size` — the reach in world units; the deflection is zero at and past it.
    /// - `inner_radius` — as a fraction of `size`, where the deflection peaks. Set it to the
    ///   radius of whatever the lens sits behind — a black hole's event horizon — and the bend is
    ///   strongest exactly where that stops covering it. Nothing is computed inside it, since a
    ///   lens with a visual can only ever have that region painted over.
    ///
    /// How fast the bend decays between the two is not authored per lens: it is
    /// the shared `lens_falloff` exponent in
    /// [`LensingFieldSettings`](crate::LensingFieldSettings), against which the
    /// profile is normalised, so the peak is `strength * size` and the rim is
    /// zero whatever that exponent is.
    Lens {
        center: Vec2,
        size: f32,
        inner_radius: f32,
    },

    /// Annular sector pushing radially outward inside the band and sector. A
    /// full explosion ring uses `arc = TAU`; a directional force-push fan uses
    /// a small arc. Gameplay animates `inner_radius` to make the wavefront
    /// expand.
    ///
    /// The push holds `strength` across the middle of the band and eases to
    /// zero over the outermost [`RING_EDGE_FADE`] of it, so it meets the
    /// surrounding field with a matching slope rather than a step. A band with
    /// an `inner_radius` eases at that edge too; a disc (`inner_radius == 0`)
    /// has no inner edge and carries full strength out of its centre. A sector
    /// (`arc < TAU`) eases across the same share of its sweep at both ends.
    Ring {
        center: Vec2,
        inner_radius: f32,
        thickness: f32,
        /// Sector start angle in radians (`0` = +x, CCW).
        start_angle: f32,
        /// Sector sweep in radians; `TAU` is a closed ring.
        arc: f32,
    },

    /// Directed band: a uniform push along `rotation`. The band extends
    /// perpendicular to the push for `±half_length`, with depth `thickness`
    /// along the push axis (centered on the line). A flat shove or sword swipe.
    Line {
        center: Vec2,
        half_length: f32,
        /// Push direction in radians.
        rotation: f32,
        thickness: f32,
    },
}

impl DeflectionShape {
    /// Lays this shape out into a [`DeflectionSource`] for the inject shader,
    /// stamping the shape tag and `strength`.
    pub fn pack(&self, strength: f32) -> DeflectionSource {
        match *self {
            DeflectionShape::Lens {
                center,
                size,
                inner_radius,
            } => DeflectionSource {
                tag_strength: Vec4::new(TAG_LENS, strength, 0.0, 0.0),
                geom_a: Vec4::new(center.x, center.y, size, 0.0),
                geom_b: Vec4::new(inner_radius, 0.0, 0.0, 0.0),
            },
            DeflectionShape::Ring {
                center,
                inner_radius,
                thickness,
                start_angle,
                arc,
            } => DeflectionSource {
                tag_strength: Vec4::new(TAG_RING, strength, 0.0, 0.0),
                geom_a: Vec4::new(center.x, center.y, inner_radius, thickness),
                geom_b: Vec4::new(start_angle, arc, 0.0, 0.0),
            },
            DeflectionShape::Line {
                center,
                half_length,
                rotation,
                thickness,
            } => DeflectionSource {
                tag_strength: Vec4::new(TAG_LINE, strength, 0.0, 0.0),
                geom_a: Vec4::new(center.x, center.y, half_length, thickness),
                geom_b: Vec4::new(rotation, 0.0, 0.0, 0.0),
            },
        }
    }

    /// Maps this locally-authored shape into world space through `transform`:
    /// the center is moved by the full affine, lengths scale by the magnitude of
    /// the transform's x scale (a mirrored entity keeps its reach), and angles
    /// rotate by its Z rotation. Lets a [`LightDeflector`] follow a moving,
    /// rotating entity for free.
    pub fn transformed_by(&self, transform: &GlobalTransform) -> Self {
        let (scale, rotation, _) = transform.to_scale_rotation_translation();
        let z_rot = rotation.to_euler(EulerRot::ZYX).0;
        let s = scale.x.abs();
        let to_world = |local: Vec2| transform.transform_point(local.extend(0.0)).truncate();
        match *self {
            DeflectionShape::Lens {
                center,
                size,
                inner_radius,
            } => DeflectionShape::Lens {
                center: to_world(center),
                size: size * s,
                // A fraction of `size`, so it stays invariant under scaling —
                // the whole profile scales with the reach.
                inner_radius,
            },
            DeflectionShape::Ring {
                center,
                inner_radius,
                thickness,
                start_angle,
                arc,
            } => DeflectionShape::Ring {
                center: to_world(center),
                inner_radius: inner_radius * s,
                thickness: thickness * s,
                start_angle: start_angle + z_rot,
                arc,
            },
            DeflectionShape::Line {
                center,
                half_length,
                rotation,
                thickness,
            } => DeflectionShape::Line {
                center: to_world(center),
                half_length: half_length * s,
                rotation: rotation + z_rot,
                thickness: thickness * s,
            },
        }
    }

    /// World-space bounding box of this shape's influence, for culling against
    /// the lens canvas.
    pub fn world_aabb(&self) -> Rect {
        match *self {
            DeflectionShape::Lens { center, size, .. } => {
                Rect::from_center_half_size(center, Vec2::splat(size))
            }
            DeflectionShape::Ring {
                center,
                inner_radius,
                thickness,
                ..
            } => Rect::from_center_half_size(center, Vec2::splat(inner_radius + thickness)),
            DeflectionShape::Line {
                center,
                half_length,
                rotation,
                thickness,
            } => {
                let dir = Vec2::from_angle(rotation);
                let perp = Vec2::new(-dir.y, dir.x);
                let half = (perp * half_length).abs() + (dir * (thickness * 0.5)).abs();
                Rect::from_center_half_size(center, half)
            }
        }
    }
}

/// Persistent deflection source carried by an entity. A system transforms the
/// local [`shape`](Self::shape) by the entity's `GlobalTransform` each frame,
/// AABB-culls it, and injects it into the field — so the source follows the
/// entity, and despawning the entity removes the source next frame. Animate an
/// expanding ring by mutating the shape's radius each frame from gameplay.
#[derive(Component, Reflect, Clone, Debug, Deref, DerefMut)]
#[reflect(Component)]
pub struct LightDeflector {
    /// Shape authored in the entity's local space.
    pub shape: DeflectionShape,
    /// Force magnitude passed to the shape's inject branch — for a `Lens` the
    /// peak deflection as a fraction of its `size`, for `Ring` / `Line` the
    /// world-space push. Dereferencing a `LightDeflector` yields this scalar, so
    /// a `PulseValue<LightDeflector>` can drive it directly.
    #[deref]
    pub strength: f32,
}

impl LightDeflector {
    /// Sets the reach of a `Lens` shape, leaving other shapes unchanged. Lets a
    /// size-animating system (a black hole, the level-ending hole) grow the
    /// deflection with whatever it drives.
    pub fn set_lens_size(&mut self, size: f32) {
        if let DeflectionShape::Lens { size: s, .. } = &mut self.shape {
            *s = size;
        }
    }

    /// Current reach of a `Lens` shape, or `None` for the other shapes. Lets a
    /// driver skip a write — and the change detection that comes with it — when
    /// the size it computed is the one already stored.
    pub fn lens_size(&self) -> Option<f32> {
        match self.shape {
            DeflectionShape::Lens { size, .. } => Some(size),
            _ => None,
        }
    }
}

/// One-shot, fire-and-forget deflection source for a single frame (e.g. a sword
/// swipe at impact), needing no entity. The [`shape`](Self::shape) is in world
/// space, fully resolved by the caller.
#[derive(Message, Reflect, Clone, Debug)]
#[reflect(Message)]
pub struct LightDeflectionRequest {
    /// Shape in world space.
    pub shape: DeflectionShape,
    /// Force magnitude passed to the shape's inject branch.
    pub strength: f32,
}

/// Axis-aligned bounding-box overlap test.
fn aabb_overlaps(a: Rect, b: Rect) -> bool {
    a.min.x <= b.max.x && a.max.x >= b.min.x && a.min.y <= b.max.y && a.max.y >= b.min.y
}

/// Gathers every deflection source into the field's source array each frame:
/// [`LightDeflector`] components (black-hole lenses, shock waves, …) and
/// one-shot [`LightDeflectionRequest`] messages. This is the single owner of the
/// inject `sources` array — `drive_lensing` only builds the visual disc/ring.
///
/// Reuses the [`LensingHoleCamera`] to derive the canvas square it AABB-culls
/// against. Components are transformed into world space by this frame's
/// transforms (see [`LensingGatherSystems`](crate::LensingGatherSystems));
/// messages arrive already in world space. Over-cap sources
/// are dropped with a `warn!` (see [`LensingFieldExtractSource::set_sources`]).
///
/// A deflector on a [`BackdropLens`] stays out of the field: its `Lens` shape
/// goes to the backdrop set, which the backdrop pass bends by directly, and its
/// Z raises that set's cut.
pub fn pack_deflection_sources(
    q_camera: Query<(Entity, &Projection), With<LensingHoleCamera>>,
    q_deflectors: Query<(Entity, &LightDeflector, Has<BackdropLens>)>,
    transforms: TransformHelper,
    mut requests: MessageReader<LightDeflectionRequest>,
    field_source: Option<ResMut<LensingFieldExtractSource>>,
) {
    let Some(mut source) = field_source else {
        requests.clear();
        return;
    };
    let Ok((camera, Projection::Orthographic(ortho))) = q_camera.single() else {
        requests.clear();
        return;
    };
    let camera_gt = match transforms.compute_global_transform(camera) {
        Ok(gt) => gt,
        Err(err) => {
            error!("lensing camera {camera}: {err}");
            requests.clear();
            return;
        }
    };

    let canvas_center = camera_gt.translation().truncate();
    let canvas_extent = crate::lens_capture_extent(ortho.area.size());
    let canvas = Rect::from_center_half_size(canvas_center, canvas_extent * 0.5);

    let mut sources: Vec<DeflectionSource> = Vec::new();
    let mut backdrop: Vec<DeflectionSource> = Vec::new();
    for (entity, deflector, behind) in &q_deflectors {
        if deflector.strength.abs() < MIN_DEFLECTION_STRENGTH {
            continue;
        }
        let gt = match transforms.compute_global_transform(entity) {
            Ok(gt) => gt,
            Err(err) => {
                error!("light deflector {entity}: {err}");
                continue;
            }
        };
        let shape = deflector.shape.transformed_by(&gt);
        if !aabb_overlaps(shape.world_aabb(), canvas) {
            continue;
        }
        if !behind {
            sources.push(shape.pack(deflector.strength));
        } else if matches!(shape, DeflectionShape::Lens { .. }) {
            backdrop.push(shape.pack(deflector.strength));
            source.backdrop.include_z(gt.translation().z);
        } else {
            warn_once!(
                "a BackdropLens bends only by a Lens shape; its other deflectors are skipped"
            );
        }
    }
    if backdrop.len() > MAX_BACKDROP_SOURCES {
        warn!(
            "backdrop deflection sources full ({MAX_BACKDROP_SOURCES}); dropped {} source(s)",
            backdrop.len() - MAX_BACKDROP_SOURCES
        );
        backdrop.truncate(MAX_BACKDROP_SOURCES);
    }
    source.backdrop.sources = backdrop;
    for req in requests.read() {
        if req.strength.abs() < MIN_DEFLECTION_STRENGTH {
            continue;
        }
        if aabb_overlaps(req.shape.world_aabb(), canvas) {
            sources.push(req.shape.pack(req.strength));
        }
    }

    source.set_sources(&sources);
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f32::consts::{FRAC_PI_2, PI, TAU};

    // WGSL `fract` is `x - floor(x)` (always in `[0, 1)`), unlike Rust's
    // sign-preserving `f32::fract`. The angle-wrap math relies on the WGSL
    // semantics, so the references below match it.
    fn wgsl_fract(x: f32) -> f32 {
        x - x.floor()
    }

    /// Rust port of `lens_force` in `lensing_field_inject.wgsl`, reading the
    /// packed geometry rows / strength. `falloff` is the shared exponent the
    /// shader takes from its uniform.
    fn lens_force_ref(
        world: Vec2,
        geom_a: Vec4,
        geom_b: Vec4,
        strength: f32,
        falloff: f32,
    ) -> Vec2 {
        let center = Vec2::new(geom_a.x, geom_a.y);
        let size = geom_a.z.max(1e-4);
        let inner = geom_b.x.clamp(1e-4, 0.99);
        let delta = world - center;
        let dist = delta.length();
        let r = dist / size;
        if r >= 1.0 || r < inner {
            return Vec2::ZERO;
        }
        let k = falloff.max(1e-3);
        let at_rim = inner.powf(k);
        let profile = ((inner / r).powf(k) - at_rim) / (1.0 - at_rim).max(1e-5);
        (delta / dist.max(1e-5)) * strength * size * profile
    }

    /// WGSL `smoothstep`: the Hermite ramp between the two edges, clamped
    /// outside them.
    fn wgsl_smoothstep(low: f32, high: f32, x: f32) -> f32 {
        let t = ((x - low) / (high - low)).clamp(0.0, 1.0);
        t * t * (3.0 - 2.0 * t)
    }

    fn ring_force_ref(world: Vec2, geom_a: Vec4, geom_b: Vec4, strength: f32) -> Vec2 {
        let center = Vec2::new(geom_a.x, geom_a.y);
        let inner = geom_a.z;
        let thick = geom_a.w;
        let arc = geom_b.y;
        let delta = world - center;
        let dist = delta.length();
        if dist < inner || dist > inner + thick {
            return Vec2::ZERO;
        }
        let ang = delta.y.atan2(delta.x);
        let from_start = wgsl_fract((ang - geom_b.x) / TAU + 1.0) * TAU;
        if from_start > arc {
            return Vec2::ZERO;
        }

        let across = (dist - inner) / thick.max(1e-5);
        let mut fade = wgsl_smoothstep(0.0, RING_EDGE_FADE, 1.0 - across);
        if inner > 0.0 {
            fade *= wgsl_smoothstep(0.0, RING_EDGE_FADE, across);
        }
        if arc < TAU {
            let ends = (RING_EDGE_FADE * arc).max(1e-5);
            fade *= wgsl_smoothstep(0.0, ends, from_start)
                * wgsl_smoothstep(0.0, ends, arc - from_start);
        }

        (delta / dist.max(1e-5)) * strength * fade
    }

    fn line_force_ref(world: Vec2, geom_a: Vec4, geom_b: Vec4, strength: f32) -> Vec2 {
        let center = Vec2::new(geom_a.x, geom_a.y);
        let half_len = geom_a.z;
        let thick = geom_a.w;
        let rot = geom_b.x;
        let dir = Vec2::new(rot.cos(), rot.sin());
        let perp = Vec2::new(-dir.y, dir.x);
        let delta = world - center;
        let along = delta.dot(dir);
        let across = delta.dot(perp);
        if across.abs() > half_len || along.abs() > thick * 0.5 {
            return Vec2::ZERO;
        }
        dir * strength
    }

    #[test]
    fn lens_packs_its_reach_and_inner_radius() {
        let center = Vec2::new(10.0, -4.0);
        let size = 3.0;
        let inner = 0.04;
        let strength = 1.85;
        let src = DeflectionShape::Lens {
            center,
            size,
            inner_radius: inner,
        }
        .pack(strength);

        assert_eq!(src.tag_strength.x, TAG_LENS);
        assert_eq!(src.tag_strength.y, strength);
        assert_eq!(src.geom_a, Vec4::new(center.x, center.y, size, 0.0));
        assert_eq!(src.geom_b, Vec4::new(inner, 0.0, 0.0, 0.0));
    }

    fn lens_at(size: f32, inner: f32, strength: f32, falloff: f32) -> impl Fn(f32) -> Vec2 {
        let src = DeflectionShape::Lens {
            center: Vec2::ZERO,
            size,
            inner_radius: inner,
        }
        .pack(strength);
        move |d: f32| lens_force_ref(Vec2::new(d, 0.0), src.geom_a, src.geom_b, strength, falloff)
    }

    /// The deflection peaks at the inner radius, falls monotonically from there,
    /// and is zero at the rim — and nothing at all is produced inside the inner
    /// radius, the region an event-horizon disc covers.
    #[test]
    fn lens_force_falls_monotonically_from_the_inner_radius() {
        let (size, inner, strength) = (40.0, 0.1, 0.1);
        let at = lens_at(size, inner, strength, 1.0);

        // Peak at the inner radius, pointing outward.
        let peak = at(size * inner);
        assert!((peak - Vec2::new(strength * size, 0.0)).length() < 1e-3);
        // Inside the inner radius: skipped outright, no work and no force.
        for r in [0.0, inner * 0.25, inner * 0.9] {
            assert_eq!(at(size * r), Vec2::ZERO, "r {r} must be skipped");
        }
        // Zero at and past the rim.
        assert_eq!(at(size), Vec2::ZERO);
        assert_eq!(at(size * 1.5), Vec2::ZERO);
        // Strictly decreasing in between.
        let mut previous = peak.length();
        for step in 1..=10 {
            let r = inner + (1.0 - inner) * step as f32 / 10.0;
            let current = at(size * r).length();
            assert!(current < previous, "r {r}: {current} >= {previous}");
            previous = current;
        }
    }

    /// The shared falloff exponent reshapes the curve without moving its ends:
    /// every exponent reads the full peak at the inner radius and zero at the
    /// rim, so retuning it globally never recalibrates an individual lens.
    #[test]
    fn falloff_exponent_is_normalised_at_both_ends() {
        let (size, inner, strength) = (40.0, 0.05, 0.1);
        for falloff in [0.25, 0.5, 1.0, 2.0, 4.0] {
            let at = lens_at(size, inner, strength, falloff);
            assert!(
                (at(size * inner).length() - strength * size).abs() < 1e-2,
                "falloff {falloff}: peak {} != {}",
                at(size * inner).length(),
                strength * size
            );
            assert!(
                at(size * 0.999).length() < strength * size * 1e-2,
                "falloff {falloff}: rim {} is not ~zero",
                at(size * 0.999).length()
            );
        }

        // Between the ends it is purely a shape knob: a smaller exponent carries
        // more of the bend outward, a larger one concentrates it inward.
        let midpoint = |falloff: f32| lens_at(size, inner, strength, falloff)(size * 0.5).length();
        assert!(midpoint(0.5) > midpoint(1.0));
        assert!(midpoint(1.0) > midpoint(2.0));
    }

    /// The inner radius moves where the bend peaks without touching how strong
    /// it is: a lens can hug a pinhead event horizon at full strength.
    #[test]
    fn inner_radius_moves_the_peak_without_scaling_it() {
        let (size, strength) = (40.0, 0.1);
        for inner in [0.4, 0.1, 0.01, 0.001] {
            let at = lens_at(size, inner, strength, 1.0);
            assert!(
                (at(size * inner).length() - strength * size).abs() < 1e-2,
                "inner {inner}: peak {} != {}",
                at(size * inner).length(),
                strength * size
            );
        }
    }

    /// The peak deflection is set by `strength` and the reach alone: shrinking
    /// the inner radius to a sliver leaves it untouched. This is what lets a tiny
    /// visual hole keep a full-strength, full-reach lens.
    #[test]
    fn lens_peak_is_independent_of_its_radii() {
        let size = 40.0;
        let strength = 0.1;
        for inner in [0.5, 0.25, 0.05, 0.005] {
            let at = lens_at(size, inner, strength, 1.0);
            let peak = at(size * inner).length();
            assert!(
                (peak - strength * size).abs() < 1e-2,
                "inner {inner}: peak {peak} != {}",
                strength * size
            );
        }
    }

    #[test]
    fn ring_full_pushes_radially_outward() {
        let center = Vec2::new(0.0, 0.0);
        let src = DeflectionShape::Ring {
            center,
            inner_radius: 4.0,
            thickness: 2.0,
            start_angle: 0.0,
            arc: TAU,
        }
        .pack(7.0);

        // Inside the band: outward push of magnitude `strength`.
        let f = ring_force_ref(Vec2::new(5.0, 0.0), src.geom_a, src.geom_b, 7.0);
        assert!((f - Vec2::new(7.0, 0.0)).length() < 1e-4);

        // Inside the inner hole and outside the band: no force.
        assert_eq!(
            ring_force_ref(Vec2::new(2.0, 0.0), src.geom_a, src.geom_b, 7.0),
            Vec2::ZERO
        );
        assert_eq!(
            ring_force_ref(Vec2::new(9.0, 0.0), src.geom_a, src.geom_b, 7.0),
            Vec2::ZERO
        );
    }

    /// A disc pushes at full strength out of its centre and eases to nothing
    /// across its outermost [`RING_EDGE_FADE`], so the push meets the
    /// surrounding field with a matching slope instead of a step.
    #[test]
    fn ring_disc_eases_out_at_its_rim() {
        let (radius, strength) = (40.0, 5.0);
        let src = DeflectionShape::Ring {
            center: Vec2::ZERO,
            inner_radius: 0.0,
            thickness: radius,
            start_angle: 0.0,
            arc: TAU,
        }
        .pack(strength);
        let at =
            |d: f32| ring_force_ref(Vec2::new(d, 0.0), src.geom_a, src.geom_b, strength).length();

        // Full strength from the centre out to where the rim fade starts.
        for r in [0.05, 0.25, 1.0 - RING_EDGE_FADE] {
            assert!(
                (at(radius * r) - strength).abs() < 1e-4,
                "r {r}: {} != {strength}",
                at(radius * r)
            );
        }

        // Strictly decreasing across the fade, and practically nothing at the rim.
        let mut previous = strength;
        for step in 1..=10 {
            let r = 1.0 - RING_EDGE_FADE * (1.0 - step as f32 / 10.0);
            let current = at(radius * r);
            assert!(current < previous, "r {r}: {current} >= {previous}");
            previous = current;
        }
        assert!(
            at(radius * 0.999) < strength * 1e-3,
            "{}",
            at(radius * 0.999)
        );
        assert_eq!(at(radius), 0.0);
        assert_eq!(at(radius * 1.5), 0.0);
    }

    /// The taper is a share of the band, so a wider ring keeps the same shape
    /// spread over more world units: the same fraction of the way in reads the
    /// same strength.
    #[test]
    fn ring_taper_scales_with_the_band() {
        let strength = 2.0;
        let magnitude_at = |thickness: f32, fraction: f32| {
            let src = DeflectionShape::Ring {
                center: Vec2::ZERO,
                inner_radius: 0.0,
                thickness,
                start_angle: 0.0,
                arc: TAU,
            }
            .pack(strength);
            ring_force_ref(
                Vec2::new(thickness * fraction, 0.0),
                src.geom_a,
                src.geom_b,
                strength,
            )
            .length()
        };

        for fraction in [0.3, 0.7, 0.9, 0.99] {
            assert!(
                (magnitude_at(25.0, fraction) - magnitude_at(60.0, fraction)).abs() < 1e-4,
                "fraction {fraction}: {} != {}",
                magnitude_at(25.0, fraction),
                magnitude_at(60.0, fraction)
            );
        }
    }

    /// A band with an inner radius eases at that edge as well — it borders the
    /// undeflected field on both sides.
    #[test]
    fn ring_band_eases_at_its_inner_edge() {
        let (inner, thickness, strength) = (10.0, 20.0, 3.0);
        let src = DeflectionShape::Ring {
            center: Vec2::ZERO,
            inner_radius: inner,
            thickness,
            start_angle: 0.0,
            arc: TAU,
        }
        .pack(strength);
        let at =
            |d: f32| ring_force_ref(Vec2::new(d, 0.0), src.geom_a, src.geom_b, strength).length();

        assert!(at(inner + thickness * 0.01) < strength * 0.1);
        assert!((at(inner + thickness * 0.5) - strength).abs() < 1e-4);
        assert!(at(inner + thickness * 0.99) < strength * 0.1);
    }

    /// A sector eases across the same share of its sweep at both ends, so a fan
    /// has no hard angular edge either.
    #[test]
    fn ring_sector_eases_at_its_ends() {
        let (arc, strength) = (FRAC_PI_2, 4.0);
        let src = DeflectionShape::Ring {
            center: Vec2::ZERO,
            inner_radius: 0.0,
            thickness: 10.0,
            start_angle: 0.0,
            arc,
        }
        .pack(strength);
        let at = |angle: f32| {
            ring_force_ref(
                Vec2::from_angle(angle) * 5.0,
                src.geom_a,
                src.geom_b,
                strength,
            )
            .length()
        };

        // Mid-sweep carries the full push; both ends fade out of it.
        assert!((at(arc * 0.5) - strength).abs() < 1e-4);
        assert!(at(arc * 0.01) < strength * 0.1);
        assert!(at(arc * 0.99) < strength * 0.1);
        // Past either end there is nothing at all.
        assert_eq!(at(-0.01), 0.0);
        assert_eq!(at(arc + 0.01), 0.0);
    }

    #[test]
    fn ring_arc_gates_by_angle_across_seam() {
        // A fan that starts at 5π/3 and sweeps π/2 wraps past the 0-angle seam,
        // covering 5π/3 → 2π → π/6.
        let geom_a = Vec4::new(0.0, 0.0, 1.0, 2.0);
        let start = 5.0 * PI / 3.0;
        let arc = FRAC_PI_2;
        let geom_b = Vec4::new(start, arc, 0.0, 0.0);

        // At angle π/12 (just past the seam): inside the swept arc.
        let inside = Vec2::from_angle(PI / 12.0) * 2.0;
        assert_ne!(ring_force_ref(inside, geom_a, geom_b, 1.0), Vec2::ZERO);

        // At angle π (opposite side): outside the arc.
        let outside = Vec2::from_angle(PI) * 2.0;
        assert_eq!(ring_force_ref(outside, geom_a, geom_b, 1.0), Vec2::ZERO);
    }

    #[test]
    fn line_pushes_along_rotation_within_band() {
        // Push along +y (rotation = π/2); band extends ±5 along x, depth 2 along y.
        let src = DeflectionShape::Line {
            center: Vec2::ZERO,
            half_length: 5.0,
            rotation: FRAC_PI_2,
            thickness: 2.0,
        }
        .pack(3.0);

        // Inside the band: push points +y with magnitude `strength`.
        let f = line_force_ref(Vec2::new(2.0, 0.0), src.geom_a, src.geom_b, 3.0);
        assert!((f - Vec2::new(0.0, 3.0)).length() < 1e-4);

        // Beyond the perpendicular half-length: no force.
        assert_eq!(
            line_force_ref(Vec2::new(6.0, 0.0), src.geom_a, src.geom_b, 3.0),
            Vec2::ZERO
        );
        // Beyond the band depth: no force.
        assert_eq!(
            line_force_ref(Vec2::new(0.0, 2.0), src.geom_a, src.geom_b, 3.0),
            Vec2::ZERO
        );
    }

    #[test]
    fn transformed_by_moves_and_rotates() {
        let transform = GlobalTransform::from(
            Transform::from_translation(Vec3::new(100.0, 50.0, 0.0))
                .with_rotation(Quat::from_rotation_z(FRAC_PI_2)),
        );
        let local = DeflectionShape::Line {
            center: Vec2::new(10.0, 0.0),
            half_length: 4.0,
            rotation: 0.0,
            thickness: 1.0,
        };
        let DeflectionShape::Line {
            center,
            rotation,
            half_length,
            ..
        } = local.transformed_by(&transform)
        else {
            panic!("expected Line");
        };

        // Local +x point (10, 0) rotates 90° CCW to (0, 10) then translates.
        assert!((center - Vec2::new(100.0, 60.0)).length() < 1e-4);
        // Push direction rotates with the entity.
        assert!((rotation - FRAC_PI_2).abs() < 1e-5);
        // No scale → length preserved.
        assert!((half_length - 4.0).abs() < 1e-5);
    }

    #[test]
    fn transformed_by_a_mirror_keeps_the_reach() {
        let transform = GlobalTransform::from(
            Transform::from_translation(Vec3::new(20.0, -5.0, 0.0))
                .with_scale(Vec3::new(-2.0, 2.0, 1.0)),
        );
        let local = DeflectionShape::Lens {
            center: Vec2::new(3.0, 1.0),
            size: 10.0,
            inner_radius: 0.1,
        };
        let DeflectionShape::Lens { center, size, .. } = local.transformed_by(&transform) else {
            panic!("expected Lens");
        };

        assert!((center - Vec2::new(14.0, -3.0)).length() < 1e-4);
        assert!((size - 20.0).abs() < 1e-5);
    }

    #[test]
    fn world_aabb_bounds_each_shape() {
        let lens = DeflectionShape::Lens {
            center: Vec2::new(2.0, 3.0),
            size: 5.0,
            inner_radius: 0.05,
        }
        .world_aabb();
        assert_eq!(lens.min, Vec2::new(-3.0, -2.0));
        assert_eq!(lens.max, Vec2::new(7.0, 8.0));

        let ring = DeflectionShape::Ring {
            center: Vec2::ZERO,
            inner_radius: 4.0,
            thickness: 2.0,
            start_angle: 0.0,
            arc: TAU,
        }
        .world_aabb();
        assert_eq!(ring.min, Vec2::splat(-6.0));
        assert_eq!(ring.max, Vec2::splat(6.0));
    }
}
