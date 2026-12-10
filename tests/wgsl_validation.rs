//! Static validation of the crate's shaders, offline (no GPU required).
//!
//! Catches struct-layout, shape-`switch` and type errors, and import
//! resolution errors, which would otherwise surface only as a pipeline error
//! at runtime.

use naga::valid::{Capabilities, ValidationFlags, Validator};

fn validate(label: &str, src: &str) {
    let module = naga::front::wgsl::parse_str(src)
        .unwrap_or_else(|e| panic!("{label}: WGSL parse error\n{}", e.emit_to_string(src)));
    Validator::new(ValidationFlags::all(), Capabilities::all())
        .validate(&module)
        .unwrap_or_else(|e| panic!("{label}: WGSL validation error: {e:?}"));
}

/// Bevy's fullscreen vertex output, which the display shader imports.
const FULLSCREEN_STUB: &str = "
#define_import_path bevy_core_pipeline::fullscreen_vertex_shader
struct FullscreenVertexOutput {
    @builtin(position) position: vec4<f32>,
    @location(0) uv: vec2<f32>,
};
";

/// The display shader composes with its real imports, and validates, in both of
/// its builds: the tile pass (no defs) and the backdrop pass (`BACKDROP`).
/// Composing also catches a local name that shadows an import alias, which
/// leaves every pipeline built from the shader waiting on a missing import.
#[test]
fn lensing_display_composes_in_every_build() {
    use naga_oil::compose::{
        ComposableModuleDescriptor, Composer, NagaModuleDescriptor, ShaderDefValue,
    };

    for defs in [&[][..], &["BACKDROP"][..]] {
        let mut composer = Composer::default().with_capabilities(Capabilities::all());
        for (path, source) in [
            ("fullscreen.wgsl", FULLSCREEN_STUB),
            (
                "color_quantize_functions.wgsl",
                include_str!("../src/shaders/color_quantize_functions.wgsl"),
            ),
            (
                "pixelate_functions.wgsl",
                include_str!("../src/shaders/pixelate_functions.wgsl"),
            ),
            (
                "blackhole_functions.wgsl",
                include_str!("../src/shaders/blackhole_functions.wgsl"),
            ),
        ] {
            if let Err(e) = composer.add_composable_module(ComposableModuleDescriptor {
                source,
                file_path: path,
                ..Default::default()
            }) {
                panic!("{path}: {}", e.emit_to_string(&composer));
            }
        }
        let shader_defs = defs
            .iter()
            .map(|def| (def.to_string(), ShaderDefValue::Bool(true)))
            .collect();
        let source = include_str!("../src/shaders/lensing_display.wgsl");
        let module = match composer.make_naga_module(NagaModuleDescriptor {
            source,
            file_path: "lensing_display.wgsl",
            shader_defs,
            ..Default::default()
        }) {
            Ok(module) => module,
            Err(e) => panic!("lensing_display {defs:?}: {}", e.emit_to_string(&composer)),
        };
        Validator::new(ValidationFlags::all(), Capabilities::all())
            .validate(&module)
            .unwrap_or_else(|e| panic!("lensing_display {defs:?}: validation error: {e:?}"));
    }
}

#[test]
fn nebula_functions_is_valid_wgsl() {
    // The function library body is pure WGSL, so naga can validate the noise,
    // nebula, and star math offline once the Bevy `#define_import_path`
    // directive is stripped. The material shader that imports it is validated by
    // the pipeline at runtime, like the other `#import`-based materials.
    let src: String = include_str!("../src/shaders/nebula_functions.wgsl")
        .lines()
        .filter(|line| !line.trim_start().starts_with('#'))
        .collect::<Vec<_>>()
        .join("\n");
    validate("nebula_functions", &src);
}

#[test]
fn blackhole_functions_is_valid_wgsl() {
    // The black hole module imports the quantization library; inline it with its
    // `cq::` prefix dropped and strip the Bevy preprocessor directives so naga
    // can validate the pair offline.
    let strip = |src: &str| -> String {
        src.lines()
            .filter(|line| !line.trim_start().starts_with('#'))
            .collect::<Vec<_>>()
            .join("\n")
    };
    let src = format!(
        "{}\n{}",
        strip(include_str!("../src/shaders/color_quantize_functions.wgsl")),
        strip(include_str!("../src/shaders/blackhole_functions.wgsl")).replace("cq::", ""),
    );
    validate("blackhole_functions", &src);
}

/// Minimal stand-in for `bevy_sprite::mesh2d_vertex_output::VertexOutput`,
/// providing the `uv` field the planet fragments read.
const PLANET_VERTEX_OUTPUT_STUB: &str = "\
struct VertexOutput {
    @builtin(position) clip_position: vec4<f32>,
    @location(0) world_position: vec4<f32>,
    @location(1) uv: vec2<f32>,
};
";

/// A planet layer shader with the shared library inlined and the naga-oil
/// `#import` / `#define_import_path` directives stripped, as plain WGSL.
fn compose_planet_layer(shader: &str) -> String {
    let common = include_str!("../src/shaders/pixel_planet_functions.wgsl");
    let mut out = String::from(PLANET_VERTEX_OUTPUT_STUB);
    for source in [common, shader] {
        for line in source.lines() {
            let trimmed = line.trim_start();
            if trimmed.starts_with("#import") || trimmed.starts_with("#define_import_path") {
                continue;
            }
            out.push_str(line);
            out.push('\n');
        }
    }
    out
}

#[test]
fn pixel_planet_shaders_are_valid_wgsl() {
    for (label, shader) in [
        (
            "pixel_planet_no_atmosphere",
            include_str!("../src/shaders/pixel_planet_no_atmosphere.wgsl"),
        ),
        (
            "pixel_planet_under",
            include_str!("../src/shaders/pixel_planet_under.wgsl"),
        ),
        (
            "pixel_planet_landmass",
            include_str!("../src/shaders/pixel_planet_landmass.wgsl"),
        ),
        (
            "pixel_planet_clouds",
            include_str!("../src/shaders/pixel_planet_clouds.wgsl"),
        ),
        (
            "pixel_planet_gas_layers",
            include_str!("../src/shaders/pixel_planet_gas_layers.wgsl"),
        ),
        (
            "pixel_planet_ring",
            include_str!("../src/shaders/pixel_planet_ring.wgsl"),
        ),
    ] {
        validate(label, &compose_planet_layer(shader));
    }
}
