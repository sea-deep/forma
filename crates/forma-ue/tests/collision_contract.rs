//! Contract tests for `crates/forma-ue/src/collision.rs` and `collision/decompose.rs`.

use forma_core::boolean::{boolean_op, BoolOp};
use forma_core::math::Vec3;
use forma_core::mesh::{Face, PolyMesh};
use forma_core::primitives::{
    make_box, make_cylinder, make_gear, make_pipe, make_sphere, make_torus,
};
use forma_core::units::Unit;
use forma_ue::collision::{
    build_colliders, quickhull_3d, verify_closed_outward_convex_hull_zup, verify_compiled_collider,
};
use forma_ue::{
    ColliderKind, CollisionConfig, CollisionMode, CompiledCollider, DiagLevel, Diagnostic,
};

fn append_mesh(dst: &mut PolyMesh, src: &PolyMesh) {
    let base = dst.verts.len();
    dst.verts.extend_from_slice(&src.verts);
    for f in &src.faces {
        let mut nf = Face::new(
            f.verts.iter().map(|&vi| vi + base).collect::<Vec<_>>(),
            f.lineage,
            f.op_id,
        );
        nf.mat_id = f.mat_id;
        dst.faces.push(nf);
    }
}

fn make_grid_boxes(nx: usize, ny: usize) -> PolyMesh {
    let mut out = PolyMesh::new();
    let mut op = 0u32;
    for ix in 0..nx {
        for iy in 0..ny {
            let mut b = make_box(0.5, 0.5, 0.5, op);
            op += 1;
            b.translate(Vec3::new(ix as f64 * 2.0, iy as f64 * 2.0, 0.0));
            append_mesh(&mut out, &b);
        }
    }
    out
}

fn make_l_bracket(arm_thickness: f64) -> PolyMesh {
    let outer = make_box(2.0, 1.0, 2.0, 0);
    let cut_w = 2.0 - arm_thickness;
    let cut_h = 2.0 - arm_thickness;
    let mut cut = make_box(cut_w + 0.2, 1.4, cut_h + 0.2, 1);
    cut.translate(Vec3::new(
        arm_thickness * 0.5 + 0.1,
        0.0,
        arm_thickness * 0.5 + 0.1,
    ));
    boolean_op(&outer, &cut, BoolOp::Difference, None, 2).expect("make the bracket fixture")
}

fn make_arch_doorway() -> PolyMesh {
    let wall = make_box(2.4, 0.6, 2.4, 0);
    let mut opening = make_box(1.0, 1.2, 1.7, 1);
    opening.translate(Vec3::new(0.0, 0.0, -0.35));
    boolean_op(&wall, &opening, BoolOp::Difference, None, 2).expect("make the doorway fixture")
}

#[test]
fn default_collision_config_matches_chaos_contract() {
    let cfg = CollisionConfig::default();
    assert_eq!(cfg.mode, CollisionMode::Auto);
    assert!(cfg.enabled);
    assert!(!cfg.decompose);
    assert_eq!(cfg.max_hulls, 32);
    assert_eq!(cfg.max_hull_verts, 16);
}

#[test]
fn explicit_modes_are_honored() {
    let cube = make_box(1.0, 1.0, 1.0, 0);
    let cyl = make_cylinder(1.0, 2.0, 48, 1);

    // None disables collision even when enabled=true and decompose=true
    let mut diags = Vec::new();
    let none_cfg = CollisionConfig {
        mode: CollisionMode::None,
        enabled: true,
        decompose: true,
        ..Default::default()
    };
    let none_cols = build_colliders(&cyl, "SM_Cyl", Unit::Meter, &none_cfg, &mut diags).unwrap();
    assert!(none_cols.is_empty());

    // Box always emits UBX_ even on cylinder
    let box_cfg = CollisionConfig {
        mode: CollisionMode::Box,
        ..Default::default()
    };
    let box_cols = build_colliders(&cyl, "SM_Cyl", Unit::Meter, &box_cfg, &mut diags).unwrap();
    assert_eq!(box_cols.len(), 1);
    assert_eq!(box_cols[0].kind, ColliderKind::BoxUbx);
    assert!(box_cols[0].name.starts_with("UBX_"));
    verify_compiled_collider(&box_cols[0]).unwrap();

    // Hull always emits UCX_ even on axis-aligned cube
    let hull_cfg = CollisionConfig {
        mode: CollisionMode::Hull,
        ..Default::default()
    };
    let hull_cols = build_colliders(&cube, "SM_Cube", Unit::Meter, &hull_cfg, &mut diags).unwrap();
    assert_eq!(hull_cols.len(), 1);
    assert_eq!(hull_cols[0].kind, ColliderKind::ConvexUcx);
    assert!(hull_cols[0].name.starts_with("UCX_"));
    verify_compiled_collider(&hull_cols[0]).unwrap();

    // Auto emits UBX_ on axis-aligned cube and capped <= 16-vert UCX_ on 48-seg cylinder
    let auto_cfg = CollisionConfig::default();
    let auto_cube = build_colliders(&cube, "SM_Cube", Unit::Meter, &auto_cfg, &mut diags).unwrap();
    assert_eq!(auto_cube.len(), 1);
    assert_eq!(auto_cube[0].kind, ColliderKind::BoxUbx);

    let auto_cyl = build_colliders(&cyl, "SM_Cyl", Unit::Meter, &auto_cfg, &mut diags).unwrap();
    assert_eq!(auto_cyl.len(), 1);
    assert_eq!(auto_cyl[0].kind, ColliderKind::ConvexUcx);
    assert!(
        auto_cyl[0].positions.len() <= 16,
        "expected default max_hull_verts <= 16, got {}",
        auto_cyl[0].positions.len()
    );
    verify_compiled_collider(&auto_cyl[0]).unwrap();
}

#[test]
fn global_max_hulls_budget_is_enforced_and_rejects_coverage_loss() {
    // 33 disconnected boxes exceed default 32 hull limit -> must return Err instead of dropping
    let boxes_33 = make_grid_boxes(11, 3);
    let mut diags = Vec::new();
    let err33 = build_colliders(
        &boxes_33,
        "SM_Grid",
        Unit::Meter,
        &CollisionConfig::default(),
        &mut diags,
    )
    .unwrap_err();
    assert!(err33.contains("33") && err33.contains("32"), "{err33}");

    // Mobile budget (8 hulls): 9 boxes must be rejected; 8 boxes must succeed
    let mobile_cfg = CollisionConfig {
        max_hulls: 8,
        ..Default::default()
    };
    let boxes_9 = make_grid_boxes(3, 3);
    let err9 =
        build_colliders(&boxes_9, "SM_Grid9", Unit::Meter, &mobile_cfg, &mut diags).unwrap_err();
    assert!(err9.contains("9") && err9.contains("8"), "{err9}");

    let boxes_8 = make_grid_boxes(4, 2);
    let ok8 = build_colliders(&boxes_8, "SM_Grid8", Unit::Meter, &mobile_cfg, &mut diags).unwrap();
    assert_eq!(ok8.len(), 8);
    for c in &ok8 {
        verify_compiled_collider(c).unwrap();
    }

    // max_hulls=0 or max_hull_verts<4 must fail cleanly rather than dropping coverage
    let zero_hulls = CollisionConfig {
        max_hulls: 0,
        ..Default::default()
    };
    assert!(build_colliders(&boxes_8, "SM_Zero", Unit::Meter, &zero_hulls, &mut diags).is_err());

    let bad_verts = CollisionConfig {
        mode: CollisionMode::Hull,
        max_hull_verts: 3,
        ..Default::default()
    };
    assert!(build_colliders(&boxes_8, "SM_Verts", Unit::Meter, &bad_verts, &mut diags).is_err());
}

#[test]
fn multi_component_decomp_respects_global_max_hulls() {
    // Two concave L-brackets in one mesh with mobile cap max_hulls = 8.
    // Original code allocated max_hulls per component (up to 16 total); global cap must hold <= 8.
    let l1 = make_l_bracket(0.4);
    let mut l2 = make_l_bracket(0.4);
    l2.translate(Vec3::new(5.0, 0.0, 0.0));
    let mut combined = PolyMesh::new();
    append_mesh(&mut combined, &l1);
    append_mesh(&mut combined, &l2);

    let cfg = CollisionConfig {
        mode: CollisionMode::Decomp,
        max_hulls: 8,
        max_hull_verts: 16,
        ..Default::default()
    };
    let mut diags = Vec::new();
    let cols = build_colliders(&combined, "SM_TwoL", Unit::Meter, &cfg, &mut diags).unwrap();
    assert!(
        cols.len() >= 4 && cols.len() <= 8,
        "expected 4..=8 global hulls across two L-brackets, got {}",
        cols.len()
    );
    // Verify both components are covered (x < 2.0 and x > 3.0)
    let left_covered = cols.iter().any(|c| c.positions.iter().any(|p| p[0] < 2.0));
    let right_covered = cols.iter().any(|c| c.positions.iter().any(|p| p[0] > 3.0));
    assert!(left_covered && right_covered, "component coverage dropped");
    for c in &cols {
        assert!(c.positions.len() <= 16);
        verify_compiled_collider(c).unwrap();
    }
}

#[test]
fn vertex_cap_is_strictly_honored_even_for_small_caps_and_rotated_boxes() {
    let cyl = make_cylinder(1.0, 2.0, 48, 0);
    for cap in [4usize, 6, 8, 12, 16] {
        let cfg = CollisionConfig {
            mode: CollisionMode::Hull,
            max_hull_verts: cap,
            ..Default::default()
        };
        let mut diags = Vec::new();
        let cols = build_colliders(&cyl, "SM_Cyl", Unit::Meter, &cfg, &mut diags).unwrap();
        assert_eq!(cols.len(), 1);
        assert!(
            cols[0].positions.len() <= cap,
            "cap={cap} exceeded: got {}",
            cols[0].positions.len()
        );
        verify_compiled_collider(&cols[0]).unwrap();
    }

    // Rotated box with max_hull_verts = 6 in Auto mode must NOT emit an 8-vertex OBB
    let mut rot_box = make_box(2.0, 0.4, 0.4, 1);
    rot_box.rotate_deg(0.0, 35.0, 0.0);
    let cfg6 = CollisionConfig {
        mode: CollisionMode::Auto,
        max_hull_verts: 6,
        ..Default::default()
    };
    let mut diags = Vec::new();
    let rcols = build_colliders(&rot_box, "SM_RotBox", Unit::Meter, &cfg6, &mut diags).unwrap();
    assert_eq!(rcols.len(), 1);
    assert!(
        rcols[0].positions.len() <= 6,
        "rotated box exceeded max_hull_verts=6: got {}",
        rcols[0].positions.len()
    );
    verify_compiled_collider(&rcols[0]).unwrap();
}

#[test]
fn quickhull_produces_true_closed_outward_convex_hulls_at_varied_scales() {
    for scale in [0.01, 1.0, 100.0] {
        let mut cyl = make_cylinder(0.5 * scale, 1.2 * scale, 32, 0);
        cyl.translate(Vec3::new(0.3 * scale, -0.2 * scale, 0.1 * scale));
        let (hv, ht) = quickhull_3d(&cyl.verts).expect("quickhull should succeed");
        verify_closed_outward_convex_hull_zup(&hv, &ht).unwrap();
    }
}

#[test]
fn voxel_guided_decomp_splits_asymmetric_l_bracket_arch_and_pipe_cleanly() {
    // 1. Asymmetric L-bracket (thin 0.25m arms on 2.0m frame: quartile 0.33/0.5/0.67 would miss)
    let asym_l = make_l_bracket(0.25);
    let cfg = CollisionConfig {
        mode: CollisionMode::Decomp,
        max_hulls: 8,
        max_hull_verts: 16,
        ..Default::default()
    };
    let mut diags = Vec::new();
    let l_cols = build_colliders(&asym_l, "SM_AsymL", Unit::Meter, &cfg, &mut diags).unwrap();
    assert!(
        l_cols.len() >= 2 && l_cols.len() <= 8,
        "expected 2..=8 hulls for asymmetric L-bracket, got {}",
        l_cols.len()
    );
    assert!(diags.iter().any(|d: &Diagnostic| {
        d.level == DiagLevel::Info
            && d.code == "COLLISION_DECOMP_SUMMARY"
            && d.message
                .contains("voxel-guided triangle BSP (V-HACD-style)")
    }));
    for c in &l_cols {
        assert!(c.positions.len() <= 16);
        verify_compiled_collider(c).unwrap();
    }
    let max_conc = l_cols.iter().map(|c| c.concavity).fold(0.0f64, f64::max);
    assert!(
        max_conc < 0.05,
        "voxel-guided step split should split asymmetric L-bracket cleanly, max_conc={max_conc}"
    );

    // 2. Arch / doorway keeps central opening clear (no collider spans x in [-0.4, 0.4] below y_yup=0.4)
    let arch = make_arch_doorway();
    let mut arch_diags = Vec::new();
    let arch_cols = build_colliders(&arch, "SM_Arch", Unit::Meter, &cfg, &mut arch_diags).unwrap();
    assert!(arch_cols.len() >= 3 && arch_cols.len() <= 8);
    for c in &arch_cols {
        verify_compiled_collider(c).unwrap();
        let min_x = c
            .positions
            .iter()
            .map(|p| p[0])
            .fold(f32::INFINITY, f32::min);
        let max_x = c
            .positions
            .iter()
            .map(|p| p[0])
            .fold(f32::NEG_INFINITY, f32::max);
        let min_y = c
            .positions
            .iter()
            .map(|p| p[1])
            .fold(f32::INFINITY, f32::min);
        if min_y < 0.3 {
            assert!(
                !(min_x < -0.45 && max_x > 0.45),
                "collider {} spans across doorway opening: x=[{min_x}, {max_x}] y_min={min_y}",
                c.name
            );
        }
    }
    for &v in &arch.verts {
        let p = zup_to_yup(v);
        let min_d = arch_cols
            .iter()
            .map(|c| collider_max_signed_dist(c, p))
            .fold(f64::INFINITY, f64::min);
        assert!(
            min_d <= 1e-4,
            "arch vertex {v:?} escaped colliders: {min_d}"
        );
    }

    // 3. Hollow pipe preserves open bore centerline
    let pipe = make_pipe(1.0, 0.6, 2.0, 24, 0).unwrap();
    let mut pipe_diags = Vec::new();
    let pipe_cols = build_colliders(&pipe, "SM_Pipe", Unit::Meter, &cfg, &mut pipe_diags).unwrap();
    assert!(pipe_cols.len() >= 4 && pipe_cols.len() <= 8);
    for c in &pipe_cols {
        verify_compiled_collider(c).unwrap();
        let mut outside_bore = false;
        for tri in c.indices.chunks_exact(3) {
            let v0 = Vec3::from_array(c.positions[tri[0] as usize].map(f64::from));
            let v1 = Vec3::from_array(c.positions[tri[1] as usize].map(f64::from));
            let v2 = Vec3::from_array(c.positions[tri[2] as usize].map(f64::from));
            let n = (v1 - v0).cross(v2 - v0);
            let nl = n.len();
            if nl > 1e-12 && n.dot(-v0) / nl > 0.05 {
                outside_bore = true;
                break;
            }
        }
        assert!(
            outside_bore,
            "pipe collider {} sealed bore centerline",
            c.name
        );
    }
    for &v in &pipe.verts {
        let p = zup_to_yup(v);
        let min_d = pipe_cols
            .iter()
            .map(|c| collider_max_signed_dist(c, p))
            .fold(f64::INFINITY, f64::min);
        assert!(
            min_d <= 1e-4,
            "pipe vertex {v:?} escaped colliders: {min_d}"
        );
    }

    // 4. X-aligned hollow pipe also preserves open bore
    let mut xpipe = make_pipe(0.5, 0.3, 2.0, 24, 0).unwrap();
    xpipe.rotate_deg(0.0, 90.0, 0.0);
    let mut xpipe_diags = Vec::new();
    let xpipe_cols =
        build_colliders(&xpipe, "SM_XPipe", Unit::Meter, &cfg, &mut xpipe_diags).unwrap();
    assert!(xpipe_cols.len() >= 4 && xpipe_cols.len() <= 8);
    for c in &xpipe_cols {
        verify_compiled_collider(c).unwrap();
        let mut outside_bore = false;
        for tri in c.indices.chunks_exact(3) {
            let v0 = Vec3::from_array(c.positions[tri[0] as usize].map(f64::from));
            let v1 = Vec3::from_array(c.positions[tri[1] as usize].map(f64::from));
            let v2 = Vec3::from_array(c.positions[tri[2] as usize].map(f64::from));
            let n = (v1 - v0).cross(v2 - v0);
            let nl = n.len();
            if nl > 1e-12 && n.dot(-v0) / nl > 0.05 {
                outside_bore = true;
                break;
            }
        }
        assert!(
            outside_bore,
            "X-pipe collider {} sealed bore centerline",
            c.name
        );
    }
}

#[test]
fn legacy_enabled_and_decompose_flags_and_thin_mm_plate() {
    let l_bracket = make_l_bracket(0.5);
    let mut diags = Vec::new();

    // Legacy enabled=false disables collision even when mode=Auto
    let disabled = CollisionConfig {
        mode: CollisionMode::Auto,
        enabled: false,
        decompose: true,
        ..Default::default()
    };
    assert!(
        build_colliders(&l_bracket, "SM_Dis", Unit::Meter, &disabled, &mut diags)
            .unwrap()
            .is_empty()
    );

    // Legacy decompose=true with mode=Auto triggers concave decomposition
    let legacy_decomp = CollisionConfig {
        mode: CollisionMode::Auto,
        enabled: true,
        decompose: true,
        max_hulls: 8,
        ..Default::default()
    };
    let cols = build_colliders(
        &l_bracket,
        "SM_LegDec",
        Unit::Meter,
        &legacy_decomp,
        &mut diags,
    )
    .unwrap();
    assert!(cols.len() >= 2 && cols.len() <= 8);
    for c in &cols {
        verify_compiled_collider(c).unwrap();
    }

    // Thin 2mm plate in Millimeter units gets padded >= 1cm (0.01m)
    let thin = make_box(200.0, 100.0, 2.0, 0);
    let thin_cols = build_colliders(
        &thin,
        "SM_Thin",
        Unit::Millimeter,
        &CollisionConfig::default(),
        &mut diags,
    )
    .unwrap();
    assert_eq!(thin_cols.len(), 1);
    verify_compiled_collider(&thin_cols[0]).unwrap();
    let min_y = thin_cols[0]
        .positions
        .iter()
        .map(|p| p[1])
        .fold(f32::INFINITY, f32::min);
    let max_y = thin_cols[0]
        .positions
        .iter()
        .map(|p| p[1])
        .fold(f32::NEG_INFINITY, f32::max);
    assert!(
        max_y - min_y >= 0.0099,
        "expected >= 1cm padding, got {}",
        max_y - min_y
    );
}

#[test]
fn hull_verifier_rejects_inverted_open_and_nonconvex_meshes() {
    let cube = make_box(1.0, 1.0, 1.0, 0);
    let (verts, tris) = quickhull_3d(&cube.verts).unwrap();
    verify_closed_outward_convex_hull_zup(&verts, &tris).unwrap();

    // Inverted winding
    let flipped: Vec<[usize; 3]> = tris.iter().map(|&[a, b, c]| [a, c, b]).collect();
    assert!(verify_closed_outward_convex_hull_zup(&verts, &flipped).is_err());

    // Open boundary (drop 1 triangle)
    assert!(verify_closed_outward_convex_hull_zup(&verts, &tris[1..]).is_err());

    // Non-convex dent (push vertex 0 inward toward center)
    let mut dented = verts;
    dented[0] = dented[0] * 0.2;
    assert!(verify_closed_outward_convex_hull_zup(&dented, &tris).is_err());
}

fn zup_to_yup(v: Vec3) -> Vec3 {
    Vec3::new(v.x, v.z, -v.y)
}

fn collider_max_signed_dist(col: &CompiledCollider, p_yup: Vec3) -> f64 {
    let mut max_d = f64::NEG_INFINITY;
    for tri in col.indices.chunks_exact(3) {
        let v0 = Vec3::from_array(col.positions[tri[0] as usize].map(f64::from));
        let v1 = Vec3::from_array(col.positions[tri[1] as usize].map(f64::from));
        let v2 = Vec3::from_array(col.positions[tri[2] as usize].map(f64::from));
        let n = (v1 - v0).cross(v2 - v0);
        let nl = n.len();
        if nl > 1e-12 {
            max_d = max_d.max((n * (1.0 / nl)).dot(p_yup - v0));
        }
    }
    max_d
}

fn collider_volume(col: &CompiledCollider) -> f64 {
    if col.positions.is_empty() || col.indices.is_empty() {
        return 0.0;
    }
    let origin = Vec3::from_array(col.positions[0].map(f64::from));
    let mut v6 = 0.0;
    for tri in col.indices.chunks_exact(3) {
        let a = Vec3::from_array(col.positions[tri[0] as usize].map(f64::from)) - origin;
        let b = Vec3::from_array(col.positions[tri[1] as usize].map(f64::from)) - origin;
        let c = Vec3::from_array(col.positions[tri[2] as usize].map(f64::from)) - origin;
        v6 += a.dot(b.cross(c));
    }
    (v6 / 6.0).abs()
}

fn mesh_volume_zup(mesh: &PolyMesh) -> f64 {
    if mesh.verts.is_empty() || mesh.faces.is_empty() {
        return 0.0;
    }
    let origin = mesh.verts[0];
    let mut v6 = 0.0;
    for fi in 0..mesh.faces.len() {
        for [ia, ib, ic] in mesh.triangulate_face(fi) {
            let a = mesh.verts[ia] - origin;
            let b = mesh.verts[ib] - origin;
            let c = mesh.verts[ic] - origin;
            v6 += a.dot(b.cross(c));
        }
    }
    (v6 / 6.0).abs()
}

fn hull_mesh_volume_zup(verts: &[Vec3], tris: &[[usize; 3]]) -> f64 {
    let origin = verts[0];
    let mut v6 = 0.0;
    for &[ia, ib, ic] in tris {
        v6 += (verts[ia] - origin).dot((verts[ib] - origin).cross(verts[ic] - origin));
    }
    (v6 / 6.0).abs()
}

#[test]
fn conservative_bounded_hulls_contain_source_points_and_preserve_true_concavity() {
    let torus = make_torus(1.0, 0.3, 32, 16, 0);
    let gear = make_gear(12, 0.1, 0.2, 20.0, 0.2, 1).unwrap();
    let cyl = make_cylinder(1.0, 2.0, 48, 2);
    let sphere = make_sphere(1.0, 24, 16, 3);

    for (name, mesh, expect_true_conc_min, expect_true_conc_max) in [
        ("SM_Torus", &torus, 0.30, 0.55),
        ("SM_Gear", &gear, 0.25, 0.50),
        ("SM_Cyl", &cyl, 0.0, 0.01),
        ("SM_Sphere", &sphere, 0.0, 0.02),
    ] {
        let mesh_vol = mesh_volume_zup(mesh);
        let (uv, ut) = quickhull_3d(&mesh.verts).unwrap();
        let uncapped_vol = hull_mesh_volume_zup(&uv, &ut);
        let expected_conc = ((uncapped_vol - mesh_vol) / uncapped_vol).clamp(0.0, 1.0);

        for cap in [4usize, 6, 8, 12, 16] {
            let cfg = CollisionConfig {
                mode: CollisionMode::Hull,
                max_hull_verts: cap,
                ..Default::default()
            };
            let mut diags = Vec::new();
            let cols = build_colliders(mesh, name, Unit::Meter, &cfg, &mut diags).unwrap();
            assert_eq!(cols.len(), 1);
            let col = &cols[0];
            assert!(
                col.positions.len() <= cap,
                "{name} cap={cap}: got {} verts",
                col.positions.len()
            );
            verify_compiled_collider(col).unwrap();

            // 1. Never silently shrinks below uncapped hull or source mesh volume
            let cvol = collider_volume(col);
            assert!(
                cvol >= uncapped_vol * 0.999 && cvol >= mesh_vol * 0.999,
                "{name} cap={cap}: collider shrank (col_vol={cvol:.6}, uncapped={uncapped_vol:.6}, mesh={mesh_vol:.6})"
            );

            // 2. Contains all source vertices
            let mut worst_dist = f64::NEG_INFINITY;
            for &v in &mesh.verts {
                worst_dist = worst_dist.max(collider_max_signed_dist(col, zup_to_yup(v)));
            }
            assert!(
                worst_dist <= 1e-4,
                "{name} cap={cap}: source vertex escaped conservative hull by {worst_dist:.6}m"
            );

            // 3. True concavity comes from uncapped hull, unaffected by vertex capping
            assert!(
                (col.concavity - expected_conc).abs() <= 1e-5,
                "{name} cap={cap}: concavity={:.6} != uncapped true concavity={expected_conc:.6}",
                col.concavity
            );
            assert!(
                col.concavity >= expect_true_conc_min && col.concavity <= expect_true_conc_max,
                "{name} cap={cap}: unexpected true concavity {:.4}",
                col.concavity
            );
        }
    }
}

#[test]
fn torus_decomp_splits_around_open_bore_and_covers_all_vertices() {
    let torus = make_torus(1.0, 0.3, 32, 16, 0);
    let mesh_vol = mesh_volume_zup(&torus);
    let (uv, ut) = quickhull_3d(&torus.verts).unwrap();
    let uncapped_whole_vol = hull_mesh_volume_zup(&uv, &ut);

    let cfg = CollisionConfig {
        mode: CollisionMode::Decomp,
        max_hulls: 8,
        max_hull_verts: 16,
        ..Default::default()
    };
    let mut diags = Vec::new();
    let cols = build_colliders(&torus, "SM_Torus", Unit::Meter, &cfg, &mut diags).unwrap();
    assert!(
        cols.len() >= 4 && cols.len() <= 8,
        "expected 4..=8 hulls for torus, got {}",
        cols.len()
    );

    let total_col_vol: f64 = cols.iter().map(collider_volume).sum();
    assert!(
        total_col_vol >= mesh_vol && total_col_vol < uncapped_whole_vol * 0.92,
        "torus total collider vol={total_col_vol:.4} out of range [mesh={mesh_vol:.4}, whole_hull={uncapped_whole_vol:.4})"
    );

    for c in &cols {
        assert!(c.positions.len() <= 16);
        verify_compiled_collider(c).unwrap();
    }

    // Bore interior (r <= 0.45, inside bore radius 0.7) must remain clear of every collider
    for r in [0.0, 0.25, 0.40] {
        let n_ang = if r == 0.0 { 1 } else { 8 };
        for ai in 0..n_ang {
            let ang = 2.0 * std::f64::consts::PI * (ai as f64) / (n_ang as f64);
            let probe = zup_to_yup(Vec3::new(r * ang.cos(), r * ang.sin(), 0.0));
            for c in &cols {
                assert!(
                    collider_max_signed_dist(c, probe) > 0.02,
                    "torus collider {} encroached into bore at r={r} ang={ang:.2}",
                    c.name
                );
            }
        }
    }

    // Every torus vertex must be conservatively covered by at least one collider
    for &v in &torus.verts {
        let p = zup_to_yup(v);
        let min_d = cols
            .iter()
            .map(|c| collider_max_signed_dist(c, p))
            .fold(f64::INFINITY, f64::min);
        assert!(
            min_d <= 1e-4,
            "torus vertex {v:?} not covered by any collider (min_dist={min_d:.6})"
        );
    }
}

#[test]
fn gear_decomp_splits_around_open_bore_and_covers_all_tooth_tips() {
    let gear = make_gear(12, 0.1, 0.2, 20.0, 0.2, 0).unwrap();
    let mesh_vol = mesh_volume_zup(&gear);
    let (uv, ut) = quickhull_3d(&gear.verts).unwrap();
    let uncapped_whole_vol = hull_mesh_volume_zup(&uv, &ut);

    let cfg = CollisionConfig {
        mode: CollisionMode::Decomp,
        max_hulls: 8,
        max_hull_verts: 16,
        ..Default::default()
    };
    let mut diags = Vec::new();
    let cols = build_colliders(&gear, "SM_Gear", Unit::Meter, &cfg, &mut diags).unwrap();
    assert!(
        cols.len() >= 4 && cols.len() <= 8,
        "expected 4..=8 hulls for gear, got {}",
        cols.len()
    );

    let total_col_vol: f64 = cols.iter().map(collider_volume).sum();
    assert!(
        total_col_vol >= mesh_vol && total_col_vol < uncapped_whole_vol,
        "gear total collider vol={total_col_vol:.4} out of range [mesh={mesh_vol:.4}, whole_hull={uncapped_whole_vol:.4})"
    );

    for c in &cols {
        assert!(c.positions.len() <= 16);
        verify_compiled_collider(c).unwrap();
    }

    // Bore interior (r <= 0.10, inside bore radius 0.20) must remain clear of every collider
    for r in [0.0, 0.08] {
        let n_ang = if r == 0.0 { 1 } else { 8 };
        for ai in 0..n_ang {
            let ang = 2.0 * std::f64::consts::PI * (ai as f64) / (n_ang as f64);
            let probe = zup_to_yup(Vec3::new(r * ang.cos(), r * ang.sin(), 0.0));
            for c in &cols {
                assert!(
                    collider_max_signed_dist(c, probe) > 0.01,
                    "gear collider {} encroached into bore at r={r} ang={ang:.2}",
                    c.name
                );
            }
        }
    }

    // Every gear vertex (including all 12 tooth tips) must be conservatively covered
    for &v in &gear.verts {
        let p = zup_to_yup(v);
        let min_d = cols
            .iter()
            .map(|c| collider_max_signed_dist(c, p))
            .fold(f64::INFINITY, f64::min);
        assert!(
            min_d <= 1e-4,
            "gear vertex {v:?} not covered by any collider (min_dist={min_d:.6})"
        );
    }
}
