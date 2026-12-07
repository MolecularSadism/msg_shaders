#![cfg_attr(bevy_lint, feature(register_tool), register_tool(bevy))]
// Benches fail fast by design: a missing resource or entity is a broken
// harness, and panicking beats silently measuring nothing.
#![cfg_attr(bevy_lint, allow(bevy::panicking_methods))]
//! GPU benchmarks for one large lensed black hole, split into what it costs.
//!
//! One hole the size of the title-screen and backdrop hero hole, centred in a
//! 1080p frame, drawn as a `BlackHoleOverlay` with a `Lens` deflector:
//!
//! - `none`: the lensing plugin and camera with no hole (floor).
//! - `scene_lens` / `scene_disc`: the hole bends the whole scene through the simulated field,
//!   without and with its accretion disc.
//! - `backdrop_lens` / `backdrop_disc`: the same hole as a `BackdropLens`, bent by formula partway
//!   through the 2D pass.
//!
//! The disc's share is `*_disc` minus `*_lens`; the lensing's is `*_lens`
//! minus `none`.
//!
//! Run:
//! ```text
//! cargo bench --bench lensing_hole_gpu
//! ```

use bevy::prelude::*;
use criterion::{BenchmarkId, Criterion, criterion_group, criterion_main};
use msg_shaders::{
    AccretionDisc, BackdropLens, BlackHoleOverlay, DeflectionShape, HoleQuantization,
    LensingHoleCamera, LensingHolePlugin, LightDeflector,
};
use msg_testing::{GpuAppTesting, GpuBenchConfig, gpu_app, gpu_app_ready};

/// Size of the offscreen image the camera renders into.
const FRAME: UVec2 = UVec2::new(1920, 1080);

/// Halo radius in world units; the camera draws one world unit per pixel.
const HOLE_SIZE: f32 = 600.0;
const SHADOW_RADIUS: f32 = 0.15;

#[derive(Clone, Copy)]
enum Hole {
    None,
    Lens,
    Disc,
}

fn hole_app(hole: Hole, backdrop: bool) -> App {
    let mut app = gpu_app();
    app.add_plugins(LensingHolePlugin);

    let target = app.offscreen_target(FRAME);
    // MSAA off as in the game: under MSAA the backdrop split is skipped.
    app.world_mut()
        .spawn((Camera2d, Msaa::Off, target, LensingHoleCamera));

    if !matches!(hole, Hole::None) {
        let disc = matches!(hole, Hole::Disc).then(|| AccretionDisc {
            spin: 1.2,
            inclination: 1.4,
            inner_ratio: 1.2,
            outer_ratio: 4.0,
            ..default()
        });
        let palette = vec![
            [0.0, 0.0, 0.0, 1.0],
            [0.9, 0.8, 0.3, 1.0],
            [0.9, 0.4, 0.1, 1.0],
            [0.5, 0.15, 0.05, 1.0],
            [1.0, 1.0, 0.9, 1.0],
        ];
        let mut entity = app.world_mut().spawn((
            BlackHoleOverlay {
                shadow_radius: SHADOW_RADIUS,
                size: HOLE_SIZE,
                disc,
                ..default()
            },
            HoleQuantization::new(palette),
            LightDeflector {
                shape: DeflectionShape::Lens {
                    center: Vec2::ZERO,
                    size: HOLE_SIZE * SHADOW_RADIUS * 4.0,
                    inner_radius: 0.25,
                },
                strength: 0.5,
            },
            Transform::from_xyz(0.0, 0.0, -10.0),
        ));
        if backdrop {
            entity.insert(BackdropLens);
        }
    }

    app
}

fn warm_up(app: &mut App) -> GpuBenchConfig {
    gpu_app_ready(app);
    for _ in 0..5 {
        app.update_gpu();
    }
    let config = GpuBenchConfig::detect(app);
    for _ in 0..config.warm_up_frames {
        app.update_gpu();
    }
    config
}

fn bench_hole(c: &mut Criterion) {
    let mut group = c.benchmark_group("lensing_hole");

    let cases = [
        ("none", Hole::None, false),
        ("scene_lens", Hole::Lens, false),
        ("scene_disc", Hole::Disc, false),
        ("backdrop_lens", Hole::Lens, true),
        ("backdrop_disc", Hole::Disc, true),
    ];
    for (label, hole, backdrop) in cases {
        let mut app = hole_app(hole, backdrop);
        let config = warm_up(&mut app);
        group.sample_size(config.sample_size);

        group.bench_function(BenchmarkId::new("frame", label), |b| {
            b.iter(|| app.update_gpu());
        });
    }

    group.finish();
}

criterion_group!(benches, bench_hole);
criterion_main!(benches);
