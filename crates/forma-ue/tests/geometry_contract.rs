use forma_core::math::Vec3;
use forma_core::mesh::{Material, PolyMesh};
use forma_core::primitives::make_box;
use forma_core::units::Unit;
use forma_core::Scene;
use forma_lang::{eval_script, Dialect};
use forma_ue::compile::{compile_mesh, compile_scene};
use forma_ue::glb::emit_glb_bytes;
use forma_ue::hygiene::srgb_to_linear;
use forma_ue::tangent::{compute_tangents, TriCornerInput};
use forma_ue::usda::emit_usda_string;
use forma_ue::verify::{verify_glb_with_options, verify_usda_with_options, VerifyOptions};
use forma_ue::{
    ColliderKind, CollisionMode, CompiledLod, DiagLevel, ExportProfile, PivotMode, UeExportConfig,
    UvMode,
};
use std::collections::BTreeMap;

const FLANGE_SCRIPT: &str = r#"
units("mm")
body = box(120, 80, 20, z0=0)
  | bevel(vertical, 8, segs=3)
  | cut(cyl(14, 40))
  | cut(cyl(6, 40), at=[(-42,-24,0), (-42,24,0), (42,-24,0), (42,24,0)])
  | mat("brushed_steel", color=(0.55, 0.65, 0.78), metallic=0.88, roughness=0.28)
collar = cyl(24, 16, z0=18)
  | cut(cyl(14, 30))
  | mat("brass_trim", color=(0.82, 0.64, 0.25), metallic=0.92, roughness=0.22)
flange = body | add(collar)
"#;

/// Group triangles in a `CompiledLod` into connected UV1 charts and compute each chart's AABB.
fn extract_uv1_chart_aabbs(lod: &CompiledLod) -> Vec<([f32; 2], [f32; 2])> {
    let mut all_uvs: Vec<[f32; 2]> = Vec::new();
    let mut tris: Vec<[usize; 3]> = Vec::new();
    for prim in &lod.primitives {
        let uv1 = prim.uv1.as_ref().expect("expected UV1 on LOD");
        let base = all_uvs.len();
        all_uvs.extend_from_slice(uv1);
        for tri in prim.indices.chunks_exact(3) {
            tris.push([
                base + tri[0] as usize,
                base + tri[1] as usize,
                base + tri[2] as usize,
            ]);
        }
    }
    let nt = tris.len();
    let mut parent: Vec<usize> = (0..nt).collect();
    fn find(p: &mut [usize], mut x: usize) -> usize {
        while p[x] != x {
            p[x] = p[p[x]];
            x = p[x];
        }
        x
    }
    let unite = |p: &mut [usize], a: usize, b: usize| {
        let ra = find(p, a);
        let rb = find(p, b);
        if ra != rb {
            p[rb] = ra;
        }
    };

    let mut vert_to_tri: BTreeMap<[i64; 2], usize> = BTreeMap::new();
    for (ti, tri) in tris.iter().enumerate() {
        for &vi in tri {
            let uv = all_uvs[vi];
            let k = [
                (uv[0] as f64 * 1e5).round() as i64,
                (uv[1] as f64 * 1e5).round() as i64,
            ];
            if let Some(&prev) = vert_to_tri.get(&k) {
                unite(&mut parent, prev, ti);
            } else {
                vert_to_tri.insert(k, ti);
            }
        }
    }

    let mut groups: BTreeMap<usize, ([f32; 2], [f32; 2])> = BTreeMap::new();
    for (ti, tri) in tris.iter().enumerate() {
        let r = find(&mut parent, ti);
        let entry = groups
            .entry(r)
            .or_insert(([f32::INFINITY; 2], [f32::NEG_INFINITY; 2]));
        for &vi in tri {
            let uv = all_uvs[vi];
            entry.0[0] = entry.0[0].min(uv[0]);
            entry.0[1] = entry.0[1].min(uv[1]);
            entry.1[0] = entry.1[0].max(uv[0]);
            entry.1[1] = entry.1[1].max(uv[1]);
        }
    }
    groups.into_values().collect()
}

fn min_chart_aabb_separation(aabbs: &[([f32; 2], [f32; 2])]) -> f32 {
    let mut min_sep = f32::INFINITY;
    for i in 0..aabbs.len() {
        for j in (i + 1)..aabbs.len() {
            let (amin, amax) = aabbs[i];
            let (bmin, bmax) = aabbs[j];
            let dx = (bmin[0] - amax[0]).max(amin[0] - bmax[0]).max(0.0);
            let dy = (bmin[1] - amax[1]).max(amin[1] - bmax[1]).max(0.0);
            min_sep = min_sep.min(dx.max(dy));
        }
    }
    min_sep
}

#[test]
fn lightmap_uv1_enforces_4_texel_gutter_at_r64_and_r128() {
    let mut scene = Scene::new();
    scene.strict_manifold = true;
    eval_script(&mut scene, Dialect::Pipe, FLANGE_SCRIPT).unwrap();

    for (profile, expected_res) in [
        (ExportProfile::Mobile, 64u32),
        (ExportProfile::Classic, 128u32),
    ] {
        let cfg = UeExportConfig::for_profile("Flange", profile);
        assert_eq!(cfg.lightmap_res, Some(expected_res));
        let asset = compile_scene(&scene, &cfg).unwrap();
        let min_gutter = 4.0f32 / (expected_res as f32);
        let outer_pad = 1.0f32 / (expected_res as f32);

        for lod in &asset.lods {
            for prim in &lod.primitives {
                let uv1 = prim.uv1.as_ref().expect("UV1 must be present");
                for &[u, v] in uv1 {
                    assert!(
                        u >= outer_pad - 1e-5
                            && u <= 1.0 - outer_pad + 1e-5
                            && v >= outer_pad - 1e-5
                            && v <= 1.0 - outer_pad + 1e-5,
                        "profile={profile:?} LOD{} UV1 [{u}, {v}] escaped [{outer_pad}, {}]",
                        lod.level,
                        1.0 - outer_pad
                    );
                }
            }
            let aabbs = extract_uv1_chart_aabbs(lod);
            assert!(
                aabbs.len() >= 2,
                "expected multiple UV1 charts on flange LOD{}, got {}",
                lod.level,
                aabbs.len()
            );
            let sep = min_chart_aabb_separation(&aabbs);
            assert!(
                sep >= min_gutter - 1e-5,
                "profile={profile:?} R={expected_res} LOD{} inter-chart gutter {sep} < {min_gutter} (4 texels)",
                lod.level
            );
        }
    }
}

#[test]
fn lightmap_uv1_survives_many_charts_core_clamp_at_r64() {
    // Construct 16 disconnected small cubes (16 * 6 = 96 charts), where core unwrap_lscm
    // clamps m_frac <= 0.05 (< 0.0625 = 4/64) while 96 charts is still geometrically feasible at R=64.
    let mut mesh = PolyMesh::new();
    for ix in 0..4 {
        for iy in 0..4 {
            let mut b = make_box(0.4, 0.4, 0.4, 0);
            let dx = ix as f64 * 1.0;
            let dy = iy as f64 * 1.0;
            for v in &mut b.verts {
                v.x += dx;
                v.y += dy;
            }
            mesh.append_mesh(&b);
        }
    }

    let mut cfg = UeExportConfig::for_profile("ManyCharts", ExportProfile::Mobile);
    cfg.collision.enabled = false;
    cfg.lods = vec![1.0];
    let asset = compile_mesh(&mesh, Unit::Meter, &cfg).unwrap();
    let aabbs = extract_uv1_chart_aabbs(&asset.lods[0]);
    assert!(
        aabbs.len() >= 96,
        "expected >=96 charts, got {}",
        aabbs.len()
    );
    let sep = min_chart_aabb_separation(&aabbs);
    let expected = 4.0 / 64.0;
    assert!(
        sep >= expected - 1e-5,
        "R=64 with {} charts had gutter {sep} < {expected}",
        aabbs.len()
    );

    let glb = emit_glb_bytes(&asset, 0, false, false).unwrap();
    let mut opts = VerifyOptions::for_profile(ExportProfile::Mobile);
    opts.require_collision = false;
    let rep = verify_glb_with_options(&glb, &opts);
    assert!(
        rep.ok && !rep.diagnostics.iter().any(|d| d.code == "UV1_OVERLAP"),
        "many-chart R=64 GLB verify failed: {:?}",
        rep.diagnostics
    );

    // Enforce the same padding contract when the requested atlas is too small.
    let mut huge = PolyMesh::new();
    for ix in 0..8 {
        for iy in 0..6 {
            let mut b = make_box(0.4, 0.4, 0.4, 0);
            for v in &mut b.verts {
                v.x += ix as f64;
                v.y += iy as f64;
            }
            huge.append_mesh(&b);
        }
    }
    assert!(compile_mesh(&huge, Unit::Meter, &cfg)
        .unwrap_err()
        .contains("four-texel gutter"));
    let mut larger_atlas = cfg;
    larger_atlas.lightmap_res = Some(128);
    assert!(compile_mesh(&huge, Unit::Meter, &larger_atlas).is_ok());
}

#[test]
fn lod_chain_has_nonoverlapping_lightmaps_on_curved_and_multi_mat_meshes() {
    let mut scene = Scene::new();
    scene.strict_manifold = true;
    eval_script(&mut scene, Dialect::Pipe, FLANGE_SCRIPT).unwrap();

    for profile in [ExportProfile::Classic, ExportProfile::Mobile] {
        let cfg = UeExportConfig::for_profile("Flange", profile);
        let asset = compile_scene(&scene, &cfg).unwrap();
        assert!(
            asset.lods.len() >= 2,
            "expected multi-LOD chain for {profile:?}"
        );

        for lod in &asset.lods {
            let glb = emit_glb_bytes(&asset, lod.level, lod.level == 0, lod.level == 0).unwrap();
            let mut opts = VerifyOptions::for_profile(profile);
            opts.require_collision = lod.level == 0;
            let rep = verify_glb_with_options(&glb, &opts);
            assert!(
                rep.ok,
                "{profile:?} LOD{} GLB verify failed: {:?}",
                lod.level, rep.diagnostics
            );
            assert!(
                !rep.diagnostics.iter().any(|d| d.code == "UV1_OVERLAP"),
                "{profile:?} LOD{} has overlapping UV1 triangles: {:?}",
                lod.level,
                rep.diagnostics
            );
        }

        let usda = emit_usda_string(&asset).unwrap();
        let urep = verify_usda_with_options(&usda, &VerifyOptions::for_profile(profile));
        assert!(
            urep.ok,
            "{profile:?} USDA verify failed: {:?}",
            urep.diagnostics
        );
    }

    // Also test a curved cylinder with >= 64 tris
    let mut s_cyl = Scene::new();
    s_cyl.strict_manifold = true;
    eval_script(
        &mut s_cyl,
        Dialect::Pipe,
        r#"units("m")
col = cyl(0.5, 2.0, z0=0, segs=32) | bevel(top, 0.05, segs=2)"#,
    )
    .unwrap();
    let cfg = UeExportConfig::for_profile("Column", ExportProfile::Classic);
    let col_asset = compile_scene(&s_cyl, &cfg).unwrap();
    assert!(col_asset.lods.len() >= 2);
    for lod in &col_asset.lods {
        let glb = emit_glb_bytes(&col_asset, lod.level, lod.level == 0, false).unwrap();
        let mut opts = VerifyOptions::for_profile(ExportProfile::Classic);
        opts.require_collision = lod.level == 0;
        let rep = verify_glb_with_options(&glb, &opts);
        assert!(
            rep.ok && !rep.diagnostics.iter().any(|d| d.code == "UV1_OVERLAP"),
            "Cylinder LOD{} UV1 overlap/fail: {:?}",
            lod.level,
            rep.diagnostics
        );
    }
}

#[test]
fn profile_checks_nanite_translucency_mobile_budgets_and_classic_low_poly_skip() {
    // 1. Classic skips LOD1+ when LOD0 < 64 tris
    let box_mesh = make_box(1.0, 1.0, 1.0, 0);
    let classic_cfg = UeExportConfig::for_profile("Cube", ExportProfile::Classic);
    let box_asset = compile_mesh(&box_mesh, Unit::Meter, &classic_cfg).unwrap();
    assert_eq!(box_asset.lods.len(), 1, "box (<64 tris) should skip LOD1+");
    assert!(box_asset
        .diagnostics
        .iter()
        .any(|d| d.code == "LOD_SKIPPED_LOW_POLY"));

    // 2. Nanite rejects alpha-blended and transmissive materials explicitly
    let mut alpha_box = make_box(1.0, 1.0, 1.0, 0);
    alpha_box.materials.push(Material {
        name: "glass".into(),
        color: [0.8, 0.9, 1.0, 0.5],
        ..Material::default()
    });
    let nanite_cfg = UeExportConfig::for_profile("Glass", ExportProfile::Nanite);
    let err_alpha = compile_mesh(&alpha_box, Unit::Meter, &nanite_cfg).unwrap_err();
    assert!(
        err_alpha.to_lowercase().contains("translucent"),
        "expected explicit Nanite translucency error, got: {err_alpha}"
    );

    let mut trans_box = make_box(1.0, 1.0, 1.0, 0);
    trans_box.materials.push(Material {
        name: "crystal".into(),
        color: [0.9, 0.9, 1.0, 1.0],
        transmission: 0.8,
        ..Material::default()
    });
    let err_trans = compile_mesh(&trans_box, Unit::Meter, &nanite_cfg).unwrap_err();
    assert!(
        err_trans.to_lowercase().contains("translucent"),
        "expected explicit Nanite transmission error, got: {err_trans}"
    );

    // 3. Mobile checks <= 2 material slots and uses [1.0, 0.40, 0.15] & R=64 & <= 8 hulls
    let mut multi_mat = make_box(1.0, 1.0, 1.0, 0);
    multi_mat.materials = vec![
        Material {
            name: "m0".into(),
            ..Material::default()
        },
        Material {
            name: "m1".into(),
            ..Material::default()
        },
        Material {
            name: "m2".into(),
            ..Material::default()
        },
    ];
    let mob_cfg = UeExportConfig::for_profile("Multi", ExportProfile::Mobile);
    assert_eq!(mob_cfg.lods, vec![1.0, 0.40, 0.15]);
    assert_eq!(mob_cfg.lightmap_res, Some(64));
    assert_eq!(mob_cfg.collision.max_hulls, 8);
    let mob_asset = compile_mesh(&multi_mat, Unit::Meter, &mob_cfg).unwrap();
    assert!(mob_asset
        .diagnostics
        .iter()
        .any(|d| d.code == "MOBILE_MATERIAL_BUDGET"));
}

#[test]
fn scale_warnings_and_strict_solid_gate() {
    let cfg = UeExportConfig::for_profile("Part", ExportProfile::Nanite);

    // 1. Scale warnings: < 1 cm and > 100 m
    let tiny = make_box(0.005, 0.005, 0.005, 0);
    let a_tiny = compile_mesh(&tiny, Unit::Meter, &cfg).unwrap();
    assert!(a_tiny
        .diagnostics
        .iter()
        .any(|d| d.code == "EXTENT_TOO_SMALL"));

    let huge = make_box(150.0, 2.0, 2.0, 0);
    let a_huge = compile_mesh(&huge, Unit::Meter, &cfg).unwrap();
    assert!(a_huge
        .diagnostics
        .iter()
        .any(|d| d.code == "EXTENT_TOO_LARGE"));

    let normal = make_box(1.0, 1.0, 1.0, 0);
    let a_norm = compile_mesh(&normal, Unit::Meter, &cfg).unwrap();
    assert!(!a_norm
        .diagnostics
        .iter()
        .any(|d| d.code == "EXTENT_TOO_SMALL" || d.code == "EXTENT_TOO_LARGE"));

    // 2. Strict solid: reject open boundary (box missing one face)
    let mut open_box = make_box(1.0, 1.0, 1.0, 0);
    open_box.faces.pop();
    assert!(compile_mesh(&open_box, Unit::Meter, &cfg).is_err());

    // 3. Strict solid: reject zero-volume single planar face
    let mut sheet = PolyMesh::new();
    let v0 = sheet.add_vert(Vec3::new(0.0, 0.0, 0.0));
    let v1 = sheet.add_vert(Vec3::new(1.0, 0.0, 0.0));
    let v2 = sheet.add_vert(Vec3::new(1.0, 1.0, 0.0));
    let v3 = sheet.add_vert(Vec3::new(0.0, 1.0, 0.0));
    sheet.add_face([v0, v1, v2, v3].as_slice(), 0, None);
    assert!(compile_mesh(&sheet, Unit::Meter, &cfg).is_err());

    // 4. Strict solid: reject non-manifold edge (3 triangles sharing one edge)
    let mut nm = make_box(1.0, 1.0, 1.0, 0);
    let extra_v = nm.add_vert(Vec3::new(0.5, 0.5, 2.0));
    let e0 = nm.faces[0].verts[0];
    let e1 = nm.faces[0].verts[1];
    nm.add_face([e0, e1, extra_v].as_slice(), 0, None);
    assert!(compile_mesh(&nm, Unit::Meter, &cfg).is_err());

    // 5. Inward-wound solid is repaired to outward CCW with warning
    let mut inv_box = make_box(1.0, 1.0, 1.0, 0);
    inv_box.flip_winding();
    let a_inv = compile_mesh(&inv_box, Unit::Meter, &cfg).unwrap();
    assert!(a_inv
        .diagnostics
        .iter()
        .any(|d| d.code == "INWARD_WINDING" && d.level == DiagLevel::Warn));
}

#[test]
fn uv0_preserve_keeps_authored_uvs_and_falls_back_to_box_when_missing() {
    // 1. Missing UVs -> Preserve falls back to BoxProj instead of erroring
    let raw_box = make_box(2.0, 1.0, 1.0, 0);
    let mut cfg = UeExportConfig::for_profile("Wall", ExportProfile::Nanite);
    cfg.uv_mode = UvMode::Preserve;
    cfg.uv_units_per_meter = 1.0;
    let a_fb = compile_mesh(&raw_box, Unit::Meter, &cfg).unwrap();
    assert!(a_fb
        .diagnostics
        .iter()
        .any(|d| d.code == "UV0_PRESERVE_FALLBACK"));
    let u_min = a_fb.lods[0].primitives[0]
        .uv0
        .iter()
        .map(|u| u[0])
        .fold(f32::INFINITY, f32::min);
    let u_max = a_fb.lods[0].primitives[0]
        .uv0
        .iter()
        .map(|u| u[0])
        .fold(f32::NEG_INFINITY, f32::max);
    assert!(
        (u_max - u_min - 2.0).abs() < 1e-4,
        "expected 2.0 box UV fallback span, got {}",
        u_max - u_min
    );

    // 2. All UVs present -> Preserve keeps exact authored UVs
    let mut authored = make_box(1.0, 1.0, 1.0, 0);
    for f in &mut authored.faces {
        f.uvs = vec![[3.25, 4.5], [3.75, 4.5], [3.75, 4.75], [3.25, 4.75]];
    }
    let a_keep = compile_mesh(&authored, Unit::Meter, &cfg).unwrap();
    assert!(!a_keep
        .diagnostics
        .iter()
        .any(|d| d.code == "UV0_PRESERVE_FALLBACK"));
    for &[u, v] in &a_keep.lods[0].primitives[0].uv0 {
        assert!((3.2..=3.8).contains(&u) && (4.4..=4.8).contains(&v));
    }

    // 3. Partial UVs across merged parts -> Preserve keeps authored part and box-projects missing
    let mut part_a = make_box(1.0, 1.0, 1.0, 0);
    part_a.materials.push(Material {
        name: "authored".into(),
        ..Material::default()
    });
    for f in &mut part_a.faces {
        f.uvs = vec![[7.0, 7.0], [7.5, 7.0], [7.5, 7.5], [7.0, 7.5]];
    }
    let mut part_b = make_box(2.0, 1.0, 1.0, 0);
    for v in &mut part_b.verts {
        v.x += 4.0;
    }
    part_b.materials.push(Material {
        name: "missing".into(),
        ..Material::default()
    });
    let mut scene = Scene::new();
    scene.set_part("a", part_a).unwrap();
    scene.set_part("b", part_b).unwrap();
    let a_partial = compile_scene(&scene, &cfg).unwrap();
    assert!(a_partial
        .diagnostics
        .iter()
        .any(|d| d.code == "UV0_PRESERVE_FALLBACK"));
    let p0_u = a_partial.lods[0].primitives[0].uv0[0][0];
    assert!(
        p0_u >= 6.9,
        "authored primitive should keep UV ~7.x, got {p0_u}"
    );
}

#[test]
fn mikktspace_corner_grouping_mirrors_poles_and_uv1_isolation() {
    // 1. Mirrored UV islands sharing (pos, norm, uv0) keep opposite tangent W signs without cancelling
    let corners_mirror = [
        TriCornerInput {
            pos: [0.0, 0.0, 0.0],
            norm: [0.0, 0.0, 1.0],
            uv0: [0.0, 0.0],
        },
        TriCornerInput {
            pos: [1.0, 0.0, 0.0],
            norm: [0.0, 0.0, 1.0],
            uv0: [1.0, 0.0],
        },
        TriCornerInput {
            pos: [0.0, 1.0, 0.0],
            norm: [0.0, 0.0, 1.0],
            uv0: [0.0, 1.0],
        },
        // Mirrored UV tri (CCW +Z normal, det < 0 in UV) meeting at (0,0,0) with same uv0=(0,0)
        TriCornerInput {
            pos: [0.0, 0.0, 0.0],
            norm: [0.0, 0.0, 1.0],
            uv0: [0.0, 0.0],
        },
        TriCornerInput {
            pos: [0.0, -1.0, 0.0],
            norm: [0.0, 0.0, 1.0],
            uv0: [0.0, -1.0],
        },
        TriCornerInput {
            pos: [1.0, 0.0, 0.0],
            norm: [0.0, 0.0, 1.0],
            uv0: [-1.0, 0.0],
        },
    ];
    let tans_m = compute_tangents(&corners_mirror);
    assert_eq!(tans_m[0][3], 1.0);
    assert_eq!(tans_m[3][3], -1.0);
    assert!((tans_m[0][0] - 1.0).abs() < 1e-4);
    assert!((tans_m[3][0] + 1.0).abs() < 1e-4);

    // 2. Smooth normals near -Z octahedral pole ([+1e-7, +1e-7, -1] vs [-1e-7, -1e-7, -1])
    // must still group together cleanly instead of splitting at octahedral seams!
    let corners_pole = [
        TriCornerInput {
            pos: [0.0, 0.0, 0.0],
            norm: [1e-7, 1e-7, -1.0],
            uv0: [0.0, 0.0],
        },
        TriCornerInput {
            pos: [1.0, 0.0, 0.0],
            norm: [0.0, 0.0, -1.0],
            uv0: [1.0, 0.0],
        },
        TriCornerInput {
            pos: [0.0, 1.0, 0.0],
            norm: [0.0, 0.0, -1.0],
            uv0: [0.0, 1.0],
        },
        // Adjacent rotated-UV tri (det > 0) at same shared corner (0,0,0) with opposite quadrant epsilon on -Z
        TriCornerInput {
            pos: [0.0, 0.0, 0.0],
            norm: [-1e-7, -1e-7, -1.0],
            uv0: [0.0, 0.0],
        },
        TriCornerInput {
            pos: [0.0, -1.0, 0.0],
            norm: [0.0, 0.0, -1.0],
            uv0: [0.70710677, -0.70710677],
        },
        TriCornerInput {
            pos: [1.0, 0.0, 0.0],
            norm: [0.0, 0.0, -1.0],
            uv0: [0.70710677, 0.70710677],
        },
    ];
    let tans_p = compute_tangents(&corners_pole);
    let diff = (tans_p[0][0] - tans_p[3][0]).abs()
        + (tans_p[0][1] - tans_p[3][1]).abs()
        + (tans_p[0][2] - tans_p[3][2]).abs();
    assert!(
        diff < 1e-4,
        "corners near -Z normal pole failed to group: {:?} vs {:?}",
        tans_p[0],
        tans_p[3]
    );

    // 3. UV1 seam on a smooth cylinder does NOT fracture shading tangents across shared UV0 corners
    let mut s = Scene::new();
    s.strict_manifold = true;
    eval_script(
        &mut s,
        Dialect::Pipe,
        r#"units("m")
c = cyl(0.5, 1.0, segs=16)"#,
    )
    .unwrap();
    let mut cfg = UeExportConfig::for_profile("SmoothCyl", ExportProfile::Classic);
    cfg.uv_mode = UvMode::BoxProj;
    let a_uv1 = compile_scene(&s, &cfg).unwrap();
    cfg.lightmap_res = None;
    let a_no_uv1 = compile_scene(&s, &cfg).unwrap();
    // Tangents at identical (pos, norm, uv0) must match with or without UV1!
    let p_with = &a_uv1.lods[0].primitives[0];
    let p_without = &a_no_uv1.lods[0].primitives[0];
    for (vi, pos) in p_without.positions.iter().enumerate() {
        let tan_ref = p_without.tangents.as_ref().unwrap()[vi];
        let norm_ref = p_without.normals[vi];
        let uv0_ref = p_without.uv0[vi];
        let matching: Vec<_> = (0..p_with.positions.len())
            .filter(|&j| {
                (p_with.positions[j][0] - pos[0]).abs() < 1e-5
                    && (p_with.positions[j][1] - pos[1]).abs() < 1e-5
                    && (p_with.positions[j][2] - pos[2]).abs() < 1e-5
                    && (p_with.normals[j][0] - norm_ref[0]).abs() < 1e-4
                    && (p_with.normals[j][1] - norm_ref[1]).abs() < 1e-4
                    && (p_with.normals[j][2] - norm_ref[2]).abs() < 1e-4
                    && (p_with.uv0[j][0] - uv0_ref[0]).abs() < 1e-5
                    && (p_with.uv0[j][1] - uv0_ref[1]).abs() < 1e-5
            })
            .collect();
        assert!(!matching.is_empty());
        for j in matching {
            let tan_u = p_with.tangents.as_ref().unwrap()[j];
            let dot = tan_ref[0] * tan_u[0] + tan_ref[1] * tan_u[1] + tan_ref[2] * tan_u[2];
            assert!(
                dot > 0.9999 && tan_ref[3] == tan_u[3],
                "UV1 seam fractured tangent at {pos:?}: {tan_ref:?} vs {tan_u:?}"
            );
        }
    }
}

#[test]
fn material_srgb_converted_to_linear_in_ir_glb_and_usda() {
    let mut b = make_box(1.0, 1.0, 1.0, 0);
    let srgb = [0.5f32, 0.2, 0.8, 0.65];
    b.materials.push(Material {
        name: "brick".into(),
        color: srgb,
        metallic: 0.1,
        roughness: 0.7,
        ..Material::default()
    });
    let cfg = UeExportConfig::for_profile("Brick", ExportProfile::Classic);
    let asset = compile_mesh(&b, Unit::Meter, &cfg).unwrap();
    let lin = asset.materials[0].color;
    assert!((lin[0] - srgb_to_linear(0.5)).abs() < 1e-6);
    assert!((lin[1] - srgb_to_linear(0.2)).abs() < 1e-6);
    assert!((lin[2] - srgb_to_linear(0.8)).abs() < 1e-6);
    assert!((lin[3] - 0.65).abs() < 1e-6, "alpha must remain linear");

    let glb = emit_glb_bytes(&asset, 0, true, true).unwrap();
    let rep = verify_glb_with_options(&glb, &VerifyOptions::for_profile(ExportProfile::Classic));
    assert!(rep.ok, "GLB failed: {:?}", rep.diagnostics);

    // Check GLB JSON baseColorFactor directly
    let json_len = u32::from_le_bytes(glb[12..16].try_into().unwrap()) as usize;
    let json: serde_json::Value = serde_json::from_slice(&glb[20..20 + json_len]).unwrap();
    let factor = json["materials"][0]["pbrMetallicRoughness"]["baseColorFactor"]
        .as_array()
        .unwrap();
    let r = factor[0].as_f64().unwrap() as f32;
    assert!(
        (r - srgb_to_linear(0.5)).abs() < 1e-5,
        "expected linear r in GLB, got {r}"
    );

    // Check USDA diffuseColor directly
    let usda = emit_usda_string(&asset).unwrap();
    assert!(
        usda.contains("0.21404"),
        "expected linear 0.21404 in USDA diffuseColor, got:\n{usda}"
    );
}

#[test]
fn pivot_modes_and_configurable_name_prefix() {
    // Off-origin box: Z-up [2..4] x [1..5] x [3..6]
    let mut b = make_box(2.0, 4.0, 3.0, 0);
    for v in &mut b.verts {
        v.x += 3.0;
        v.y += 3.0;
        v.z += 4.5;
    }

    let bounds_yup = |pivot: PivotMode| -> ([f32; 3], [f32; 3]) {
        let mut cfg = UeExportConfig::for_profile("Wall", ExportProfile::Nanite);
        cfg.pivot = pivot;
        cfg.collision.enabled = false;
        let a = compile_mesh(&b, Unit::Meter, &cfg).unwrap();
        let mut mn = [f32::INFINITY; 3];
        let mut mx = [f32::NEG_INFINITY; 3];
        for p in &a.lods[0].primitives[0].positions {
            for k in 0..3 {
                mn[k] = mn[k].min(p[k]);
                mx[k] = mx[k].max(p[k]);
            }
        }
        (mn, mx)
    };

    // BottomCenter: X=[-1,1], Y=[0,3], Z=[-2,2] (Y-up RH)
    let (mn_bc, mx_bc) = bounds_yup(PivotMode::BottomCenter);
    assert!((mn_bc[0] + 1.0).abs() < 1e-4 && (mx_bc[0] - 1.0).abs() < 1e-4);
    assert!(mn_bc[1].abs() < 1e-4 && (mx_bc[1] - 3.0).abs() < 1e-4);
    assert!((mn_bc[2] + 2.0).abs() < 1e-4 && (mx_bc[2] - 2.0).abs() < 1e-4);

    // Corner: Z-up min=(0,0,0), max=(2,4,3) -> Y-up X=[0,2], Y=[0,3], Z=[-4,0]
    let (mn_c, mx_c) = bounds_yup(PivotMode::Corner);
    assert!(mn_c[0].abs() < 1e-4 && (mx_c[0] - 2.0).abs() < 1e-4);
    assert!(mn_c[1].abs() < 1e-4 && (mx_c[1] - 3.0).abs() < 1e-4);
    assert!((mn_c[2] + 4.0).abs() < 1e-4 && mx_c[2].abs() < 1e-4);

    // Origin / Keep: preserve authored coordinates Z-up [2..4, 1..5, 3..6] -> Y-up [2..4, 3..6, -5..-1]
    for mode in [PivotMode::Origin, PivotMode::Keep] {
        let (mn_o, mx_o) = bounds_yup(mode);
        assert!((mn_o[0] - 2.0).abs() < 1e-4 && (mx_o[0] - 4.0).abs() < 1e-4);
        assert!((mn_o[1] - 3.0).abs() < 1e-4 && (mx_o[1] - 6.0).abs() < 1e-4);
        assert!((mn_o[2] + 5.0).abs() < 1e-4 && (mx_o[2] + 1.0).abs() < 1e-4);
    }

    // Name prefix policy
    let mut pcfg = UeExportConfig::for_profile("Wall_A_01", ExportProfile::Nanite);
    pcfg.name_prefix = Some("S_".into());
    assert_eq!(
        compile_mesh(&b, Unit::Meter, &pcfg).unwrap().name,
        "S_Wall_A_01"
    );
    pcfg.asset_name = "S_Wall_A_01".into();
    assert_eq!(
        compile_mesh(&b, Unit::Meter, &pcfg).unwrap().name,
        "S_Wall_A_01"
    );
    pcfg.name_prefix = None;
    pcfg.asset_name = "Wall_A_01".into();
    assert_eq!(
        compile_mesh(&b, Unit::Meter, &pcfg).unwrap().name,
        "SM_Wall_A_01"
    );
}

#[test]
fn scene_merge_default_per_part_winding_and_collision_modes() {
    let mut a = make_box(1.0, 1.0, 1.0, 0);
    a.materials.push(Material {
        name: "mat_a".into(),
        ..Material::default()
    });
    let mut b = make_box(2.0, 2.0, 2.0, 0);
    for v in &mut b.verts {
        v.x += 5.0;
    }
    b.materials.push(Material {
        name: "mat_b".into(),
        ..Material::default()
    });
    b.flip_winding(); // inward-wound second part larger than first part!

    let mut scene = Scene::new();
    scene.set_part("a", a).unwrap();
    scene.set_part("b", b).unwrap();

    let cfg = UeExportConfig::for_profile("Assembly", ExportProfile::Nanite);
    assert!(cfg.merge_scene, "merge_scene must default to true");
    let merged = compile_scene(&scene, &cfg).unwrap();
    assert_eq!(merged.materials.len(), 2);
    assert_eq!(merged.colliders.len(), 2);
    // Verify BOTH primitives have positive signed volume (part 'a' wasn't inverted!)
    for prim in &merged.lods[0].primitives {
        let mut vol6 = 0.0f64;
        for tri in prim.indices.chunks_exact(3) {
            let p0 = prim.positions[tri[0] as usize];
            let p1 = prim.positions[tri[1] as usize];
            let p2 = prim.positions[tri[2] as usize];
            vol6 += (p0[0] as f64)
                * ((p1[1] as f64) * (p2[2] as f64) - (p1[2] as f64) * (p2[1] as f64))
                + (p0[1] as f64)
                    * ((p1[2] as f64) * (p2[0] as f64) - (p1[0] as f64) * (p2[2] as f64))
                + (p0[2] as f64)
                    * ((p1[0] as f64) * (p2[1] as f64) - (p1[1] as f64) * (p2[0] as f64));
        }
        assert!(
            vol6 > 0.5,
            "primitive mat_id={} had negative/zero volume {vol6}",
            prim.mat_id
        );
    }

    // Explicit collision modes via UeExportConfig.collision.mode
    let cyl_mesh = {
        let mut s = Scene::new();
        eval_script(
            &mut s,
            Dialect::Pipe,
            "units(\"m\")\nc = cyl(0.5, 1.0, segs=16)",
        )
        .unwrap();
        s.get_part("c").unwrap().as_ref().clone()
    };
    let mut box_col_cfg = UeExportConfig::for_profile("ColBox", ExportProfile::Nanite);
    box_col_cfg.collision.mode = CollisionMode::Box;
    let a_box = compile_mesh(&cyl_mesh, Unit::Meter, &box_col_cfg).unwrap();
    assert_eq!(a_box.colliders[0].kind, ColliderKind::BoxUbx);

    let mut hull_col_cfg = UeExportConfig::for_profile("ColHull", ExportProfile::Nanite);
    hull_col_cfg.collision.mode = CollisionMode::Hull;
    let a_hull = compile_mesh(&make_box(1.0, 1.0, 1.0, 0), Unit::Meter, &hull_col_cfg).unwrap();
    assert_eq!(a_hull.colliders[0].kind, ColliderKind::ConvexUcx);

    let mut none_col_cfg = UeExportConfig::for_profile("ColNone", ExportProfile::Nanite);
    none_col_cfg.collision.mode = CollisionMode::None;
    let a_none = compile_mesh(&cyl_mesh, Unit::Meter, &none_col_cfg).unwrap();
    assert!(a_none.colliders.is_empty());
}

#[test]
fn tier2_sockets_with_corner_pivot_and_vertex_masks_preserved() {
    let mut b = make_box(2.0, 2.0, 1.0, 0);
    for v in &mut b.verts {
        v.x += 5.0;
        v.y += 5.0;
        v.z += 5.0;
    }
    let mut cfg = UeExportConfig::for_profile("Crate", ExportProfile::Classic);
    cfg.pivot = PivotMode::Corner;
    cfg.socket_tags = vec!["top".into()];
    cfg.vertex_masks = true;
    let asset = compile_mesh(&b, Unit::Meter, &cfg).unwrap();
    assert_eq!(asset.sockets.len(), 1);
    // Corner pivot places Z-up min at (0,0,0) -> top center in Z-up is (1, 1, 1) -> Y-up (1, 1, -1)
    let t = asset.sockets[0].translation;
    assert!((t[0] - 1.0).abs() < 1e-4 && (t[1] - 1.0).abs() < 1e-4 && (t[2] + 1.0).abs() < 1e-4);
    let primitive = &asset.lods[0].primitives[0];
    let colors = primitive.colors.as_ref().unwrap();
    for (position, &[cavity, wear, height, blend]) in primitive.positions.iter().zip(colors) {
        assert_eq!(cavity, 0);
        assert!(wear > 0);
        assert_eq!(height, if position[1] == 0.0 { 0 } else { 255 });
        assert_eq!(
            blend, colors[0][3],
            "blend is constant within one component"
        );
    }
    let usd = forma_ue::usda::emit_usda_string(&asset).unwrap();
    for name in ["ao", "edgeWear", "height", "blend"] {
        assert!(usd.contains(&format!("primvars:{name}")));
    }
}
