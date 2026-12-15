// ============================================================================
// LENSING DISPLAY - Gravitational-lensing pass over the tiles lenses reach
// ============================================================================
// Distorts the lit scene already rendered into the view target. The CPU bins
// every deflection source and hole into fixed-size screen tiles; only tiles
// something reaches are drawn (`tile_vertex` / `tile_fragment`). Per pixel the
// shader reconstructs the world position, sums the deflection of the sources
// listed for its tile, projects the deflected world position back to screen
// space, and reads the lit scene there from a copy of the view. The photon ring
// and event-horizon disc of the holes listed for the tile are drawn on top, in
// world space.
//
// The photon ring / shadow edge is the only region that pays for world-pixel
// snapping and palette quantization: a fragment outside the ring band returns
// the smoothly-sampled lit scene and never runs the snap or the palette match.
//
// Accretion discs have their own entry point, `disc_fragment`, run as a
// separate pass blended over the view right after the lens pass that owns
// their holes, so a hole's deflector bends only what lies behind it.
//
// Built with BACKDROP, `fragment` runs over the whole screen partway through
// the 2D transparent pass for the backdrop lenses, bending by their `Lens`
// shapes (`backdrop_sources`).
// ============================================================================

#import bevy_core_pipeline::fullscreen_vertex_shader::FullscreenVertexOutput
#import msg_shaders::color_quantize_functions as cq
#import msg_shaders::pixelate_functions as px
#import msg_shaders::blackhole_functions as bh

// One lens, packed into four vec4 rows. Must match `LensData` in material.rs.
struct LensData {
    // xy = world center, z = halo radius (`size`), w = shadow_radius.
    center_size_shadow: vec4<f32>,
    // x = pixel grid (0 screen, 1 hole), y = photon_ring_width,
    // z = photon_ring_intensity, w = z-rotation (radians).
    strength_ring: vec4<f32>,
    photon_ring_color: vec4<f32>,
    black_color: vec4<f32>,
    // Multi-color ring; the first `ring_pattern.x` slots are used.
    ring_colors: array<vec4<f32>, 4>,
    // x = ring color count (0 = photon_ring_color only), y = streak length in
    // art pixels, z = scatter fraction, w = seed.
    ring_pattern: vec4<f32>,
    // x = edge mode (0 dither, 1 cutoff, 2 gradient, 3 additive, 4 bands),
    // y = dither pattern (dither) or jitter in bands (bands), z = cutoff
    // threshold (cutoff) or rim width in art pixels (bands). Read only when
    // `ring_pattern.x > 0`.
    ring_edge: vec4<f32>,
    // x = animation clock in seconds, y = shimmer rate (changes per second per
    // cell, 0 = still), z = drift along the ring in art pixels per second.
    ring_motion: vec4<f32>,
};

const MAX_LENSES: u32 = 64u;

// One black hole drawn over the warp. Must match `DiscData` in material.rs.
struct DiscData {
    params: bh::BlackHoleMaterial,
    // xy = world center, z = z-rotation (radians), w = world radius past which
    // the hole draws nothing.
    center_rotation_bound: vec4<f32>,
    // xy = world units per centered-UV unit along the hole's local axes; a
    // negative component mirrors that axis. z = pixel grid (0 screen, 1 hole).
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
    // Multiplier on every source's deflection.
    force_scale: f32,
    // The render target's size in physical pixels.
    target_size: vec2<f32>,
    // Every deflection source in view; the scene pass bends by these.
    sources: array<DeflectionSource, 64>,
    source_count: u32,
    // Scene pass: the full-target UV rect copied into `scene_tex`, xy = min,
    // zw = max. Samples are clamped into it.
    copy_rect: vec4<f32>,
};

@group(0) @binding(0) var scene_tex: texture_2d<f32>;
@group(0) @binding(1) var scene_sampler: sampler;
@group(0) @binding(4) var<uniform> u: LensingDisplay;

#ifndef BACKDROP
// One drawn tile of the scene pass: its top-left corner in target pixels and
// the slices of `tile_indices` listing the sources and lenses that reach it.
struct CanvasTile {
    origin: vec2<u32>,
    sources: vec2<u32>,
    lenses: vec2<u32>,
};

@group(0) @binding(6) var<storage, read> tiles: array<CanvasTile>;
@group(0) @binding(7) var<storage, read> tile_indices: array<u32>;
#endif
// Palette lookup table: nearest palette color baked over the linear-RGB cube,
// point-loaded (no sampler) in place of the per-pixel Oklab palette loop.
// Unused when `quantization.palette_size == 0`.
@group(0) @binding(5) var palette_lut: texture_3d<f32>;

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
#ifndef BACKDROP
        return textureSampleLevel(scene_tex, scene_sampler, clamp(sample_uv, u.copy_rect.xy, u.copy_rect.zw), 0.0).rgb;
#else
        return textureSampleLevel(scene_tex, scene_sampler, sample_uv, 0.0).rgb;
#endif
    }

    // Mirror the off-screen sample back across the edge(s) it crossed. When
    // mirroring is disabled (`edge_mirror.z == 0`) the sample is left as-is and
    // the clamp-to-edge sampler carries it.
    let mirrored = vec2<f32>(
        reflect_coord(sample_uv.x, lo.x, hi.x),
        reflect_coord(sample_uv.y, lo.y, hi.y),
    );
#ifndef BACKDROP
    let src_uv = clamp(mix(sample_uv, mirrored, u.edge_mirror.z), u.copy_rect.xy, u.copy_rect.zw);
#else
    let src_uv = mix(sample_uv, mirrored, u.edge_mirror.z);
#endif
    let color = textureSampleLevel(scene_tex, scene_sampler, src_uv, 0.0).rgb;

    // Beyond the mirrored guard band, ramp toward the fallback color. `t` is 1.0
    // at the band's outer edge and grows with overshoot; the ramp spans one more
    // band width. With zero fallback alpha this is a no-op and mirroring stands.
    let margin = max(u.edge_mirror.xy, vec2<f32>(1e-6));
    let t = max(over.x / margin.x, over.y / margin.y);
    let blend = clamp(t - 1.0, 0.0, 1.0) * u.edge_fallback_color.a;
    return mix(color, u.edge_fallback_color.rgb, blend);
}

// Radial outward deflection of one `Lens` source, falling from its peak at the
// inner radius to zero at the reach:
//
//   profile(r) = ((inner/r)^k - inner^k) / (1 - inner^k)
//
// with `k` the shared `lens_falloff`. Nothing bends inside the inner radius.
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

const TAU: f32 = 6.283185307179586;

// Must match `RING_EDGE_FADE` in sources.rs.
const RING_EDGE_FADE: f32 = 0.45;

// Outward push inside an annular sector, easing to zero across the outer
// `RING_EDGE_FADE` of the band (and of the sweep, for a sector).
fn ring_force(world: vec2<f32>, source: DeflectionSource) -> vec2<f32> {
    let center = source.geom_a.xy;
    let inner  = source.geom_a.z;
    let thick  = source.geom_a.w;
    let arc    = source.geom_b.y;
    let delta  = world - center;
    let dist   = length(delta);
    if dist < inner || dist > inner + thick {
        return vec2<f32>(0.0);
    }
    let ang = atan2(delta.y, delta.x);
    let from_start = fract((ang - source.geom_b.x) / TAU + 1.0) * TAU;
    if from_start > arc {
        return vec2<f32>(0.0);
    }
    let across = (dist - inner) / max(thick, 1e-5);
    var fade = smoothstep(0.0, RING_EDGE_FADE, 1.0 - across);
    if inner > 0.0 {
        fade = fade * smoothstep(0.0, RING_EDGE_FADE, across);
    }
    if arc < TAU {
        let ends = max(RING_EDGE_FADE * arc, 1e-5);
        fade = fade
            * smoothstep(0.0, ends, from_start)
            * smoothstep(0.0, ends, arc - from_start);
    }
    return (delta / max(dist, 1e-5)) * source.tag_strength.y * fade;
}

// Uniform directional push inside a band.
fn line_force(world: vec2<f32>, source: DeflectionSource) -> vec2<f32> {
    let center   = source.geom_a.xy;
    let half_len = source.geom_a.z;
    let thick    = source.geom_a.w;
    let rot      = source.geom_b.x;
    let dir  = vec2<f32>(cos(rot), sin(rot));
    let perp = vec2<f32>(-dir.y, dir.x);
    let delta  = world - center;
    let along  = dot(delta, dir);
    let across = dot(delta, perp);
    if abs(across) > half_len || abs(along) > thick * 0.5 {
        return vec2<f32>(0.0);
    }
    return dir * source.tag_strength.y;
}

// Deflection of one source of any shape.
fn source_force(world: vec2<f32>, source: DeflectionSource) -> vec2<f32> {
    switch u32(source.tag_strength.x) {
        case 0u: { return lens_force(world, source); }
        case 1u: { return ring_force(world, source); }
        case 2u: { return line_force(world, source); }
        default: { return vec2<f32>(0.0); }
    }
}

// The tile the current scene-pass fragment belongs to.
var<private> current_tile: u32 = 0u;

// Number of lenses the current fragment tests, and the `j`th of them.
fn lens_list_len() -> u32 {
#ifndef BACKDROP
    return tiles[current_tile].lenses.y;
#else
    return min(u.count, MAX_LENSES);
#endif
}

fn lens_list_at(j: u32) -> u32 {
#ifndef BACKDROP
    return tile_indices[tiles[current_tile].lenses.x + j];
#else
    return j;
#endif
}

// World-space deflection at a world position.
fn deflection(world: vec2<f32>) -> vec2<f32> {
    var total = vec2<f32>(0.0);
#ifdef BACKDROP
    let count = min(u.backdrop_source_count, MAX_BACKDROP_SOURCES);
    for (var i = 0u; i < count; i = i + 1u) {
        total += lens_force(world, u.backdrop_sources[i]);
    }
#else
    let slice = tiles[current_tile].sources;
    for (var j = 0u; j < slice.y; j = j + 1u) {
        total += source_force(world, u.sources[tile_indices[slice.x + j]]);
    }
#endif
    return total * u.force_scale;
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
// Shimmer beat of lens `i`'s cell `cell_index`: advances `ring_motion.y` times
// a second, each cell on its own phase, so a cell's random choices change at
// most that often and never in step with its neighbours. `0` while still.
fn shimmer_beat(i: u32, cell_index: vec2<f32>) -> u32 {
    let motion = u.lenses[i].ring_motion;
    if motion.y <= 0.0 {
        return 0u;
    }
    let index = vec2<i32>(cell_index);
    let phase = hash3_01(index.x, index.y, u32(u.lenses[i].ring_pattern.w) ^ 0x165667b1u);
    return u32(floor(motion.x * motion.y + phase));
}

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
    let motion = u.lenses[i].ring_motion;
    let arc = (atan2(snapped.y, snapped.x) - angle) * dist / unit + motion.x * motion.z;
    let streak = i32(floor(arc / pattern.y));
    var pick = hash3_01(row, streak, seed);
    let scatter = vec2<i32>(cell_index);
    let beat = hash_u32(shimmer_beat(i, cell_index));
    if hash3_01(scatter.x, scatter.y, seed ^ 0x9e3779b9u ^ beat) < pattern.z {
        pick = hash3_01(scatter.x, scatter.y, seed ^ 0x85ebca6bu ^ beat);
    }
    let index = min(u32(pick * f32(count)), count - 1u);
    return u.lenses[i].ring_colors[index].rgb;
}

// Band of lens `i`'s banded rim (`RingEdge::Bands`) at a cell `rim` art pixels
// out from the shadow edge, or -1 past the rim. The rim is `ring_edge.z` art
// pixels wide, one equal band per ring color, the first innermost. Each cell
// moves its band boundaries by its own offset of up to half `ring_edge.y`
// bands either way, so neighbouring colors mix and the outer edge frays; the
// innermost band never opens a gap at the horizon. The offset is keyed to the
// art pixel of the hole's own frame holding the cell center (`snapped`, turned
// back by `angle`), so the pattern rides and turns with the hole on either
// grid, and a hole that changes size shifts its cells across the boundaries.
fn rim_band(i: u32, rim: f32, snapped: vec2<f32>, angle: f32, cell: f32) -> i32 {
    let lens = u.lenses[i];
    let count = i32(lens.ring_pattern.x);
    let width = max(lens.ring_edge.z, 1e-5);
    let index = vec2<i32>(floor(px::rotate2d(snapped, -angle) / max(cell, 1e-6)));
    let beat = hash_u32(shimmer_beat(i, vec2<f32>(index)));
    let noise = hash3_01(index.x, index.y, u32(lens.ring_pattern.w) ^ 0x27d4eb2du ^ beat) - 0.5;
    let band = i32(floor(rim / width * f32(count) + noise * lens.ring_edge.y));
    if band >= count {
        return -1;
    }
    return max(band, 0);
}

// One art-pixel cell of the screen grid: its index and its center's world-space
// offset from the grid's anchor pixel.
struct ScreenCell {
    index: vec2<f32>,
    offset: vec2<f32>,
};

// The art-pixel cell holding the fragment at `frag_px` (pixel-center
// coordinates of the full target), on a grid of `art_pixel_scale`-pixel cells
// anchored at the pixel corner nearest to the world point `anchor`. The grid is
// laid out in screen pixels, so every cell edge falls between pixels and every
// cell covers exactly the same square block of them, at any sub-pixel anchor
// position and any camera or hole rotation.
//
// The offset is measured from the anchor pixel, not from `anchor` itself, so it
// depends only on the cell index: a hole drifting by less than a pixel shades
// every cell the same, and its whole pattern steps one screen pixel at a time.
fn screen_cell(frag_px: vec2<f32>, anchor: vec2<f32>) -> ScreenCell {
    let target_size = u.target_size;
    let n = u.art_pixel_scale;
    let anchor_px = round(uv_from_world(anchor) * target_size);
    let index = floor((frag_px - anchor_px) / n);
    let center_px = anchor_px + (index + vec2<f32>(0.5)) * n;
    let offset = world_from_uv(center_px / target_size) - world_from_uv(anchor_px / target_size);
    return ScreenCell(index, offset);
}

// The art-pixel cell holding `world` on a grid of `cell`-sized squares turned by
// `angle` and anchored on `anchor`: the hole's own pixels, which rotate with it.
// The cells cannot line up with screen pixels, so each screen pixel takes the
// cell its center falls in, as a rotated sprite does.
fn hole_cell(world: vec2<f32>, anchor: vec2<f32>, angle: f32, cell: f32) -> ScreenCell {
    let local = px::rotate2d(world - anchor, -angle);
    let index = floor(local / cell);
    let offset = px::rotate2d((index + vec2<f32>(0.5)) * cell, angle);
    return ScreenCell(index, offset);
}

// The cell holding the fragment on the grid `mode` selects: the screen's (0) or
// the hole's own, turned by `angle` (1).
fn grid_cell(
    mode: f32,
    world: vec2<f32>,
    frag_px: vec2<f32>,
    anchor: vec2<f32>,
    angle: f32,
    cell: f32,
) -> ScreenCell {
    if mode > 0.5 {
        return hole_cell(world, anchor, angle, cell);
    }
    return screen_cell(frag_px, anchor);
}

// The accretion discs covering `world`, composited in order,
// premultiplied. Each is snapped to its art-pixel grid anchored on its center,
// as a mesh on the pixel canvas would be.
fn discs_at(world: vec2<f32>, frag_px: vec2<f32>, cell: f32) -> vec4<f32> {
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
        let screen = grid_cell(
            disc.axis_scale.z,
            world,
            frag_px,
            disc.center_rotation_bound.xy,
            disc.center_rotation_bound.z,
            cell,
        );
        let snapped = screen.offset;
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
    let world = world_from_uv(in.uv);
    let cell = u.art_pixel_scale * px::world_units_per_pixel(world);
    return discs_at(world, in.position.xy, cell);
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

    let count = lens_list_len();
    for (var j = 0u; j < count; j = j + 1u) {
        let i = lens_list_at(j);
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

        // Snap to the hole's art-pixel grid anchored on its center — the grid
        // its accretion disc uses — so the horizon, ring and disc share one set
        // of pixel blocks: the screen's, or the hole's own turned with it. A
        // whole art-pixel cell shares one snapped offset, so the horizon disc
        // and ring band step in pixel blocks, not smooth circles.
        let screen = grid_cell(lens.strength_ring.x, world, frag_px, center, angle, cell);
        let snapped = screen.offset;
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
        if patterned && mode == 4u {
            // Banded rim: measured in art pixels from the shadow edge, not
            // from the glow, so it keeps its pixel width at every hole size.
            if !in_horizon {
                let band = rim_band(i, (length(snapped) - shadow_world) / cell, snapped, angle, cell);
                if band >= 0 {
                    over_alpha = 1.0;
                    over_color = lens.ring_colors[u32(band)].rgb;
                }
            }
        } else if ring_i > 0.0 {
            let color = ring_color(i, snapped, screen.index, angle, rs * size, cell);
            if !patterned || mode == 3u {
                ring_accum += color * ring_i;
                ring_strength = max(ring_strength, ring_i);
            } else {
                let coverage = min(ring_i, 1.0);
                var alpha = coverage;
                if mode == 0u {
                    var threshold = cq::get_dither_threshold_raw(screen.index, u32(lens.ring_edge.y));
                    if lens.ring_motion.y > 0.0 {
                        // Shimmering: the cell's threshold moves each beat, so the
                        // dithered edge twinkles at the shimmer rate.
                        let index = vec2<i32>(screen.index);
                        let beat = hash_u32(shimmer_beat(i, screen.index));
                        threshold = fract(threshold + hash3_01(index.x, index.y, beat ^ 0x2545f491u));
                    }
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

#ifndef BACKDROP
struct TileVertexOutput {
    @builtin(position) position: vec4<f32>,
    // Full-target UV.
    @location(0) uv: vec2<f32>,
    @location(1) @interpolate(flat) tile: u32,
};

// Side of a tile in target pixels. Must match `TILE_PX` in display.rs.
const TILE_PX: f32 = 64.0;

@vertex
fn tile_vertex(
    @builtin(vertex_index) vertex_index: u32,
    @builtin(instance_index) instance_index: u32,
) -> TileVertexOutput {
    var corners = array<vec2<f32>, 6>(
        vec2<f32>(0.0, 0.0),
        vec2<f32>(1.0, 0.0),
        vec2<f32>(1.0, 1.0),
        vec2<f32>(0.0, 0.0),
        vec2<f32>(1.0, 1.0),
        vec2<f32>(0.0, 1.0),
    );
    let origin = vec2<f32>(tiles[instance_index].origin);
    let viewport_max = (u.viewport_rect.xy + u.viewport_rect.zw) * u.target_size;
    let corner = min(origin + corners[vertex_index] * TILE_PX, viewport_max);
    let uv = corner / u.target_size;
    var out: TileVertexOutput;
    out.position = vec4<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, 0.0, 1.0);
    out.uv = uv;
    out.tile = instance_index;
    return out;
}

@fragment
fn tile_fragment(in: TileVertexOutput) -> @location(0) vec4<f32> {
    current_tile = in.tile;
    let world = world_from_uv(in.uv);
    let cell = u.art_pixel_scale * px::world_units_per_pixel(world);
    return vec4<f32>(warped(world, in.position.xy, cell).rgb, 1.0);
}
#endif
