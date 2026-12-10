// Gravitational-lensing display.
//
// Each frame the display pass bins every deflection source and black-hole
// overlay into the screen tiles its reach touches, copies the part of the lit
// view those tiles read, and draws the tiles back over the view: per pixel it
// sums the deflection of the sources reaching that tile and draws the photon
// ring and event horizon of the holes reaching it. Nothing outside the tiles is
// drawn, and nothing runs while no source or hole is in view.

pub(crate) mod display;
pub(crate) mod extract;
pub mod sources;

use bevy::prelude::*;

use crate::lensing_field::{display::LensingDisplayPlugin, extract::LensingFieldExtractPlugin};

/// Runtime-tunable parameters for the lensing display.
///
/// Insert this resource to override defaults. Changes take effect on the
/// next frame.
#[derive(Resource, Clone, Reflect)]
#[reflect(Resource)]
pub struct LensingFieldSettings {
    /// Multiplier on every source's deflection.
    pub force_scale: f32,
    /// Falloff exponent shared by every `Lens` deflection source: how fast the
    /// bend decays from a lens's inner radius out to its reach.
    ///
    /// `1.0` is the physical inverse-distance law; below `1.0` the bend carries
    /// further out, above it concentrates near the inner radius. This is one
    /// global shape knob rather than a per-lens field, because the profile is
    /// normalised against it — every lens reads `1.0` at its inner radius and
    /// `0.0` at its reach whatever this is set to. Retuning it therefore
    /// reshapes every lens at once without recalibrating any of them, and an
    /// individual effect only ever authors its own reach.
    pub lens_falloff: f32,
    /// Width, in screen pixels, of the mirrored guard band outside the rendered
    /// viewport. A deflected sample that lands off-screen reads the scene
    /// mirrored back across the nearest edge instead of the clamped border texel
    /// (which otherwise smears into a band). `0.0` disables mirroring and leaves
    /// off-screen samples clamped.
    pub edge_mirror_px: f32,
    /// Linear-RGBA color blended in beyond the mirrored guard band, where a
    /// sample lands too far off-screen for mirroring to stay plausible. The
    /// alpha is the blend strength at full overshoot; `0.0` alpha keeps the
    /// mirror (or clamp, when `edge_mirror_px` is `0.0`) with no color fallback.
    pub edge_fallback_color: Vec4,
}

impl Default for LensingFieldSettings {
    fn default() -> Self {
        Self {
            force_scale: 1.0,
            lens_falloff: 1.0,
            edge_mirror_px: 16.0,
            edge_fallback_color: Vec4::ZERO,
        }
    }
}

/// Plugin that manages the lensing display.
///
/// Add this alongside [`crate::LensingHolePlugin`].
pub struct LensingFieldPlugin;

impl Plugin for LensingFieldPlugin {
    fn build(&self, app: &mut App) {
        app.register_type::<LensingFieldSettings>();
        app.init_resource::<LensingFieldSettings>();
        app.register_type::<sources::LightDeflector>();
        app.register_type::<sources::DeflectionShape>();
        app.add_message::<sources::LightDeflectionRequest>();
        app.add_plugins((LensingFieldExtractPlugin, LensingDisplayPlugin));
    }
}
