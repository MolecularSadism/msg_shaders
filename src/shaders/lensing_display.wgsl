// ============================================================================
// LENSING DISPLAY - Full-screen gravitational-lensing post-process
// ============================================================================
// Distorts the lit scene already rendered into the view target. For each screen
// pixel it reconstructs the world position, samples the GPU-simulated deflection
// field at that world position, projects the deflected world position back to
// screen space, and reads the lit scene there. The photon ring and event-horizon
// disc are drawn per-lens on top, in world space.
//
// The photon ring / shadow edge is the only region that pays for world-pixel
// snapping and palette quantization: a fragment outside the ring band returns
// the smoothly-sampled lit scene and never runs the snap or the palette match.
//
// Unlike the canvas-strategy material, nothing is sampled from an offscreen
// scene capture: the source is the live, lit view target, so the lens warps the
// final image at full screen resolution.
//
// Accretion discs have their own entry point, `disc_fragment`, run as a
// separate pass blended over the view right after the lens pass that owns
// their holes, so a hole's deflector bends only what lies behind it. Keeping
// `blackhole_functions::shade` out of `fragment` keeps the lens pass, which
// runs over the whole screen, small.
//
// Built with BACKDROP, the pass runs partway through the 2D transparent pass
// for the backdrop lenses: it bends by their `Lens` shapes directly
// (`backdrop_sources`) instead of sampling the field, which holds only the
// lenses drawn over the whole scene.
// ============================================================================

#import bevy_core_pipeline::fullscreen_vertex_shader::FullscreenVertexOutput
#import msg_shaders::color_quantize_functions as cq
#import msg_shaders::pixelate_functions as px
#import msg_shaders::blackhole_functions as bh

// One lens, packed into four vec4 rows. Must match `LensData` in material.rs.
struct LensData {
    // xy = world center, z = halo radius (`size`), w = shadow_radius.
    center_size_shadow: vec4<f32>,
    // x = lensing_strength, y = photon_ring_width, z = photon_ring_intensity.
    strength_ring: vec4<f32>,
    photon_ring_color: vec4<f32>,
    black_color: vec4<f32>,
    // Multi-color ring; the first `ring_pattern.x` slots are used.
    ring_colors: array<vec4<f32>, 4>,
    // x = ring color count (0 = photon_ring_color only), y = streak length in
    // art pixels, z = scatter fraction, w = seed.
    ring_pattern: vec4<f32>,
    // x = edge mode (0 dither, 1 cutoff, 2 gradient, 3 additive), y = dither
    // pattern, z = cutoff threshold. Read only when `ring_pattern.x > 0`.
    ring_edge: vec4<f32>,
};

const MAX_LENSES: u32 = 64u;

// One black hole drawn over the warp. Must match `DiscData` in material.rs.
struct DiscData {
    params: bh::BlackHoleMaterial,
    // xy = world center, z = z-rotation (radians), w = world radius past which
    // the hole draws nothing.
    center_rotation_bound: vec4<f32>,
    // xy = world units per centered-UV unit along the hole's local axes; a
    // negative component mirrors that axis.
    axis_scale: vec4<f32>,
};

const MAX_DISCS: u32 = 4u;

// One shape-tagged deflection source. Must match `DeflectionSource` in
// sources.rs; the backdrop pass reads `Lens` sources only.
struct DeflectionSource {
    // x = shape tag, y = strength, zw reserved.
    tag_strength: vec4<f32>,
    // Lens: (center.xy, size, unused).
    geom_a: vec4<f32>,
    // Lens: (inner_radius as a fraction of size, 0, 0, 0).
    geom_b: vec4<f32>,
};

// Must match `MAX_BACKDROP_SOURCES` in extract.rs.
const MAX_BACKDROP_SOURCES: u32 = 8u;

// Must match `ColorQuantizeUniforms` field order in quantize_material.rs.
struct QuantizationSettings {
    palette: array<vec4<f32>, 64>,
    palette_oklab: array<vec4<f32>, 64>,
    palette_size: u32,
    alpha_cutoff: f32,
    dither_pattern: u32,
    transparency_floor: f32,
};

struct LensingDisplay {
    clip_from_world: mat4x4<f32>,
    world_from_clip: mat4x4<f32>,
    // xy = canvas world-space center, zw = canvas world-space extent.
    canvas_center_extent: vec4<f32>,
    // xy = viewport origin / target size, zw = viewport size / target size.
    // (0, 0, 1, 1) when no viewport is set (full-target render).
    viewport_rect: vec4<f32>,
    // xy = mirror guard-band width per axis in full-target UV, z = mirror enable
    // (1 on / 0 off), w unused.
    edge_mirror: vec4<f32>,
    // Linear-RGBA fallback color blended beyond the mirrored band; a = strength.
    edge_fallback_color: vec4<f32>,
    quantization: QuantizationSettings,
    count: u32,
    // Physical pixels per art pixel, from the camera projection. Keeps the
    // pixel grid at a fixed screen-space block size across projection changes.
    art_pixel_scale: f32,
    disc_count: u32,
    lenses: array<LensData, 64>,
    discs: array<DiscData, 4>,
    // `Lens` sources the backdrop pass bends by; unused by the scene pass.
    backdrop_sources: array<DeflectionSource, 8>,
    backdrop_source_count: u32,
    // Falloff exponent shared by every `Lens` source.
    lens_falloff: f32,
    // Multiplier on the field's injected force, applied to the backdrop bend.
    force_scale: f32,
    // The render target's size in physical pixels.
    target_size: vec2<f32>,
};

@group(0) @binding(0) var scene_tex: texture_2d<f32>;
@group(0) @binding(1) var scene_sampler: sampler;
@group(0) @binding(2) var velocity_field_tex: texture_2d<f32>;
@group(0) @binding(3) var velocity_field_sampler: sampler;
@group(0) @binding(4) var<uniform> u: LensingDisplay;
// Palette lookup table: nearest palette color baked over the linear-RGB cube,
// point-loaded (no sampler) in place of the per-pixel Oklab palette loop.
// Unused when `quantization.palette_size == 0`.
@group(0) @binding(5) var palette_lut: texture_3d<f32>;

// Map a world position to the field's canvas UV. The canvas is a square,
// world-axis-aligned region centered on `canvas_center_extent.xy`; V is flipped
// because world +y is up while texture V points down.
fn canvas_uv(world: vec2<f32>) -> vec2<f32> {
    let center = u.canvas_center_extent.xy;
    let extent = max(u.canvas_center_extent.zw, vec2<f32>(1e-5, 1e-5));
    let uv = (world - center) / extent + vec2<f32>(0.5);
    return vec2<f32>(uv.x, 1.0 - uv.y);
}

// Reconstruct the world-space position of a screen pixel from its full-target UV.
//
// The display pass renders to the full target texture without a GPU viewport,
// so `in.uv` spans the entire target. The camera's clip_from_world is sized to
// the sub-window viewport (e.g. the dev inspector game area). Correct by
// converting the full-target UV to a viewport-relative UV first, then to NDC.
fn world_from_uv(uv: vec2<f32>) -> vec2<f32> {
    let vp_uv = (uv - u.viewport_rect.xy) / max(u.viewport_rect.zw, vec2<f32>(1e-5));
    let ndc = vec2<f32>(vp_uv.x * 2.0 - 1.0, 1.0 - vp_uv.y * 2.0);
    let world = u.world_from_clip * vec4<f32>(ndc, 0.0, 1.0);
    return world.xy / world.w;
}

// Project a world-space position to full-target UV.
//
// Produces a UV suitable for sampling the full-target scene texture, accounting
// for the viewport sub-region that clip_from_world maps to.
fn uv_from_world(world: vec2<f32>) -> vec2<f32> {
    let clip = u.clip_from_world * vec4<f32>(world, 0.0, 1.0);
    let ndc = clip.xy / clip.w;
    let vp_uv = vec2<f32>(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
    return u.viewport_rect.xy + vp_uv * u.viewport_rect.zw;
}

// Reflect a coordinate that falls outside `[lo, hi]` back inside, across the
// nearest edge (a single fold). Coordinates already inside pass through. Used to
// fill the guard band: the region just off-screen mirrors the interior instead
// of repeating the clamped border texel.
fn reflect_coord(s: f32, lo: f32, hi: f32) -> f32 {
    if s < lo {
        return lo + (lo - s);
    }
    if s > hi {
        return hi - (s - hi);
    }
    return s;
}

// Read the lit scene at a projected sample UV, resolving samples that land
// outside the rendered viewport. The valid region is `viewport_rect`; a sample
// past it would otherwise clamp to the border texel and smear into a band. It is
// instead mirrored back across the crossed edge(s), then — for samples too far
// out for mirroring to stay plausible — blended toward the configured fallback
// color. `textureSampleLevel` keeps the read in per-fragment control flow
// (implicit-derivative sampling demands uniformity).
fn scene_at(sample_uv: vec2<f32>) -> vec3<f32> {
    let lo = u.viewport_rect.xy;
    let hi = u.viewport_rect.xy + u.viewport_rect.zw;
    // Per-axis distance the sample lands outside the rendered region (0 inside).
    let over = max(max(lo - sample_uv, sample_uv - hi), vec2<f32>(0.0));

    // Inside the rendered region: straight read, no edge handling.
    if over.x <= 0.0 && over.y <= 0.0 {
        return textureSampleLevel(scene_tex, scene_sampler, sample_uv, 0.0).rgb;
    }

    // Mirror the off-screen sample back across the edge(s) it crossed. When
    // mirroring is disabled (`edge_mirror.z == 0`) the sample is left as-is and
    // the clamp-to-edge sampler carries it.
    let mirrored = vec2<f32>(
        reflect_coord(sample_uv.x, lo.x, hi.x),
        reflect_coord(sample_uv.y, lo.y, hi.y),
    );
    let src_uv = mix(sample_uv, mirrored, u.edge_mirror.z);
    let color = textureSampleLevel(scene_tex, scene_sampler, src_uv, 0.0).rgb;

    // Beyond the mirrored guard band, ramp toward the fallback color. `t` is 1.0
    // at the band's outer edge and grows with overshoot; the ramp spans one more
    // band width. With zero fallback alpha this is a no-op and mirroring stands.
    let margin = max(u.edge_mirror.xy, vec2<f32>(1e-6));
    let t = max(over.x / margin.x, over.y / margin.y);
    let blend = clamp(t - 1.0, 0.0, 1.0) * u.edge_fallback_color.a;
    return mix(color, u.edge_fallback_color.rgb, blend);
}

// Radial outward deflection of one `Lens` source: `lens_force` in
// lensing_field_inject.wgsl, the force the field injects for the same source.
fn lens_force(world: vec2<f32>, source: DeflectionSource) -> vec2<f32> {
    let center = source.geom_a.xy;
    let size   = max(source.geom_a.z, 1e-4);
    let inner  = clamp(source.geom_b.x, 1e-4, 0.99);
    let delta  = world - center;
    let dist   = length(delta);
    let r      = dist / size;
    if r >= 1.0 || r < inner {
        return vec2<f32>(0.0);
    }
    let k       = max(u.lens_falloff, 1e-3);
    let at_rim  = pow(inner, k);
    let profile = (pow(inner / r, k) - at_rim) / max(1.0 - at_rim, 1e-5);
    return (delta / max(dist, 1e-5)) * source.tag_strength.y * source.geom_a.z * profile;
}

// World-space deflection at a world position.
fn deflection(world: vec2<f32>) -> vec2<f32> {
#ifdef BACKDROP
    // The field's steady state for a static source with no decay: the injected
    // force scaled as the inject pass scales it.
    var total = vec2<f32>(0.0);
    let count = min(u.backdrop_source_count, MAX_BACKDROP_SOURCES);
    for (var i = 0u; i < count; i = i + 1u) {
        total += lens_force(world, u.backdrop_sources[i]);
    }
    return total * u.force_scale;
#else
    return textureSample(velocity_field_tex, velocity_field_sampler, canvas_uv(world)).rg;
#endif
}

// Lit scene at a world position: deflect, project the deflected world position
// back to screen, sample the view target.
fn lensed_scene(world: vec2<f32>) -> vec3<f32> {
    let sample_uv = uv_from_world(world - deflection(world));
    return scene_at(sample_uv);
}

// Palette-quantize a color; pass-through when no palette is configured. The
// nearest-palette match comes from the baked LUT (`palette_lut`) instead of a
// per-pixel loop, so the photon-ring band no longer pays a `palette_size`-long
// Oklab search per fragment when the hole grows to near-full coverage.
fn maybe_quantize(color: vec4<f32>, dither_pos: vec2<f32>) -> vec4<f32> {
    if u.quantization.palette_size == 0u {
        return color;
    }
    return cq::quantize_color_lut(
        color,
        dither_pos,
        palette_lut,
        u.quantization.palette_size,
        u.quantization.alpha_cutoff,
        u.quantization.transparency_floor,
        u.quantization.dither_pattern,
    );
}

// Integer hash (PCG output permutation) mapped to [0, 1).
fn hash_u32(seed: u32) -> u32 {
    let state = seed * 747796405u + 2891336453u;
    let word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}

fn hash3_01(a: i32, b: i32, c: u32) -> f32 {
    let h = hash_u32(bitcast<u32>(a) ^ hash_u32(bitcast<u32>(b) ^ hash_u32(c)));
    return f32(h) / 4294967296.0;
}

// Photon-ring color of one art-pixel cell of lens `i`. `snapped` is the cell's
// center relative to the hole in world units, `cell_index` the cell's index on
// the screen grid, `angle` the hole's z-rotation and `edge` the shadow radius.
// Cells are grouped into rows by distance from the shadow edge and into streaks
// of `ring_pattern.y` cells along each row, measured from the hole's rotated
// axis so the pattern turns with the hole; a streak shares one color, and a
// `ring_pattern.z` fraction of cells picks its own.
fn ring_color(
    i: u32,
    snapped: vec2<f32>,
    cell_index: vec2<f32>,
    angle: f32,
    edge: f32,
    cell: f32,
) -> vec3<f32> {
    let pattern = u.lenses[i].ring_pattern;
    let count = u32(pattern.x);
    if count == 0u {
        return u.lenses[i].photon_ring_color.rgb;
    }
    let seed = u32(pattern.w);
    let unit = max(cell, 1e-6);
    let dist = length(snapped);
    let row = i32(floor((dist - edge) / unit));
    let arc = (atan2(snapped.y, snapped.x) - angle) * dist / unit;
    let streak = i32(floor(arc / pattern.y));
    var pick = hash3_01(row, streak, seed);
    let scatter = vec2<i32>(cell_index);
    if hash3_01(scatter.x, scatter.y, seed ^ 0x9e3779b9u) < pattern.z {
        pick = hash3_01(scatter.x, scatter.y, seed ^ 0x85ebca6bu);
    }
    let index = min(u32(pick * f32(count)), count - 1u);
    return u.lenses[i].ring_colors[index].rgb;
}

// One art-pixel cell of the screen grid: its index and its center in world space.
struct ScreenCell {
    index: vec2<f32>,
    world: vec2<f32>,
};

// The art-pixel cell holding the fragment at `frag_px` (pixel-center
// coordinates of the full target), on a grid of `art_pixel_scale`-pixel cells
// anchored at the pixel corner nearest to the world point `anchor`. The grid is
// laid out in screen pixels, so every cell edge falls between pixels and every
// cell covers exactly the same square block of them, at any sub-pixel anchor
// position and any camera or hole rotation.
fn screen_cell(frag_px: vec2<f32>, anchor: vec2<f32>) -> ScreenCell {
    let target_size = u.target_size;
    let n = u.art_pixel_scale;
    let anchor_px = round(uv_from_world(anchor) * target_size);
    let index = floor((frag_px - anchor_px) / n);
    let center_px = anchor_px + (index + vec2<f32>(0.5)) * n;
    return ScreenCell(index, world_from_uv(center_px / target_size));
}

// The accretion discs covering `world`, composited in order,
// premultiplied. Each is snapped to the screen's art-pixel grid anchored on its
// center, as a mesh on the pixel canvas would be.
fn discs_at(world: vec2<f32>, frag_px: vec2<f32>) -> vec4<f32> {
    var out = vec4<f32>(0.0);
    let quantize = bh::QuantizeParams(
        u.quantization.palette_size,
        u.quantization.alpha_cutoff,
        u.quantization.dither_pattern,
        u.quantization.transparency_floor,
    );
    let count = min(u.disc_count, MAX_DISCS);
    for (var i = 0u; i < count; i = i + 1u) {
        let disc = u.discs[i];
        let centered = world - disc.center_rotation_bound.xy;
        if length(centered) > disc.center_rotation_bound.w {
            continue;
        }
        let screen = screen_cell(frag_px, disc.center_rotation_bound.xy);
        let snapped = screen.world - disc.center_rotation_bound.xy;
        let local = px::rotate2d(snapped, -disc.center_rotation_bound.z) / disc.axis_scale.xy;
        // The material's quad UV: V points down, `centered = (uv - 0.5) * outer_scale`.
        let src_uv = vec2<f32>(local.x, -local.y) / disc.params.outer_scale + vec2<f32>(0.5);
        let color = bh::shade(src_uv, screen.index, disc.params, quantize, palette_lut);
        out = vec4<f32>(color.rgb * color.a + out.rgb * (1.0 - color.a), color.a + out.a * (1.0 - color.a));
    }
    return out;
}

@fragment
fn fragment(in: FullscreenVertexOutput) -> @location(0) vec4<f32> {
    let world = world_from_uv(in.uv);

    // Pixel size for the photon ring and shadow edge: the world span of one
    // displayed art pixel, from the live world-to-pixel conversion (never a
    // hardcoded ratio). The grid is anchored per lens (below), not to the world,
    // so the hole keeps smooth sub-pixel movement while its edge reads as blocks.
    let cell = u.art_pixel_scale * px::world_units_per_pixel(world);

    return vec4<f32>(warped(world, in.position.xy, cell).rgb, 1.0);
}

// The accretion discs, premultiplied, for blending over the lensed view. The
// pass is scissored to the discs' screen bounds.
@fragment
fn disc_fragment(in: FullscreenVertexOutput) -> @location(0) vec4<f32> {
    return discs_at(world_from_uv(in.uv), in.position.xy);
}

// The lensed scene with every lens's photon ring and event horizon on top.
fn warped(world: vec2<f32>, frag_px: vec2<f32>, cell: f32) -> vec4<f32> {
    var ring_accum = vec3<f32>(0.0);
    var ring_strength = 0.0;
    // Patterned ring drawn over the scene (dither, cutoff, gradient edges): the
    // most opaque lens's color and opacity.
    var over_color = vec3<f32>(0.0);
    var over_alpha = 0.0;
    var horizon = false;
    var horizon_color = vec3<f32>(0.0);
    // The art-pixel cell index of the lens owning this fragment: the dither phase.
    var active_index = vec2<f32>(0.0);
    var active_weight = -1.0;

    let count = min(u.count, MAX_LENSES);
    for (var i = 0u; i < count; i = i + 1u) {
        let lens = u.lenses[i];
        let center = lens.center_size_shadow.xy;
        let size = max(lens.center_size_shadow.z, 1e-4);
        let rs = lens.center_size_shadow.w;

        let angle = lens.strength_ring.w; // hole z-rotation in radians
        let centered = world - center;
        let r_raw = length(centered) / size; // rs at horizon, 1 at outer rim.
        if r_raw > 1.0 {
            continue;
        }

        // Snap to the screen's art-pixel grid anchored on the hole's center —
        // the grid the accretion disc uses — so the horizon, ring and disc share
        // one set of pixel blocks. Neither the hole's nor the camera's rotation
        // turns the grid; the hole's only turns the ring pattern (`ring_color`).
        // A whole art-pixel cell shares one snapped offset, so the horizon disc
        // and ring band step in pixel blocks, not smooth circles.
        let screen = screen_cell(frag_px, center);
        let snapped = screen.world - center;
        let r = length(snapped) / size; // ring band, measured from the cell center

        // EVENT HORIZON: solid black wherever a cell's *center* lies inside the
        // shadow radius (any lens wins). Measuring to the snapped cell center —
        // the same distance the photon ring uses below — instead of the cell's
        // nearest edge drops the corner cells, so the disc reads as a pixel
        // circle at every size. The nearest-edge test instead fills any cell the
        // circle merely grazes, which at a few-pixel radius squares the shadow
        // off into a block (corner cells sit only ~half a cell farther than edge
        // cells). The floor at the cell's half-diagonal keeps the central block
        // lit so the shadow steps down to a 2×2 and never blinks out at the
        // bottom of a size pulse rather than rounding away one pixel at a time.
        let shadow_world = max(rs * size, cell * 0.708);
        let in_horizon = length(snapped) < shadow_world;
        if in_horizon {
            horizon = true;
            horizon_color = lens.black_color.rgb;
        }

        // PHOTON RING: Gaussian glow just outside rs via mul-chain.
        let ring_t = clamp(1.0 - (r - rs) / (lens.strength_ring.y * 6.0), 0.0, 1.0);
        let ring_t2 = ring_t * ring_t;
        let ring_i = ring_t2 * ring_t2 * lens.strength_ring.z;
        let mode = u32(lens.ring_edge.x);
        let patterned = lens.ring_pattern.x > 0.0;
        if ring_i > 0.0 {
            let color = ring_color(i, snapped, screen.index, angle, rs * size, cell);
            if !patterned || mode == 3u {
                ring_accum += color * ring_i;
                ring_strength = max(ring_strength, ring_i);
            } else {
                let coverage = min(ring_i, 1.0);
                var alpha = coverage;
                if mode == 0u {
                    let threshold = cq::get_dither_threshold_raw(screen.index, u32(lens.ring_edge.y));
                    alpha = select(0.0, 1.0, coverage > threshold);
                } else if mode == 1u {
                    alpha = select(0.0, 1.0, coverage >= lens.ring_edge.z);
                }
                if alpha > over_alpha {
                    over_alpha = alpha;
                    over_color = color;
                }
            }
        }

        // Horizon dominates; otherwise the strongest ring owns the fragment's center.
        let weight = select(ring_i, 1e9, in_horizon);
        if weight > active_weight {
            active_weight = weight;
            active_index = screen.index;
        }
    }

    // Interior of the event horizon is a solid color, pre-snapped to the ring
    // palette on the CPU (`LensData.black_color`). Returning it directly is the
    // early-out for the full-coverage cinematic: every covered fragment writes a
    // constant color and skips both the deflected scene read and the per-pixel
    // palette match. The pixel-snapped edge is carried by the snapped radius `r`,
    // so the shadow boundary still reads as blocks.
    if horizon {
        return vec4<f32>(horizon_color, 1.0);
    }

    // An opaque patterned ring cell is its exact color: no scene read, no
    // palette match.
    if over_alpha >= 1.0 {
        return vec4<f32>(over_color, 1.0);
    }

    // Dither phase per art-pixel cell of the owning lens's grid, so the
    // quantized blocks stay locked to the hole as it moves.
    let dither_pos = active_index;

    // The lit scene plus any ring glow. Fragments outside the ring band stop
    // here, so the palette match below runs only on the ring.
    let ring_mask = max(clamp(ring_strength, 0.0, 1.0), over_alpha);
    let lit = lensed_scene(world) + ring_accum;
    let scene = vec4<f32>(mix(lit, over_color, over_alpha), 1.0);
    if ring_mask <= 0.0 {
        return scene;
    }

    // Photon ring / shadow edge only: palette-quantize with one Bayer threshold
    // per art-pixel cell, mixed in by the ring mask.
    let quantized = maybe_quantize(scene, dither_pos);
    return mix(scene, quantized, ring_mask);
}
