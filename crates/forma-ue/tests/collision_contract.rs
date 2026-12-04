//! Contract tests for `crates/forma-ue/src/collision.rs` and `collision/decompose.rs`.

use forma_core::math::Vec3;
use forma_core::mesh::{Face, PolyMesh};
use forma_core::primitives::{make_box, make_cylinder, make_gear, make_sphere, make_torus};
use forma_core::units::Unit;
use forma_ue::collision::{
    build_colliders, quickhull_3d, verify_closed_outward_convex_hull_zup, verify_compiled_collider,
};
use forma_ue::{ColliderKind, CollisionConfig, CollisionMode, CompiledCollider};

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

#[test]
fn default_collision_config_matches_chaos_contract() {
    let cfg = CollisionConfig::default();
    assert_eq!(cfg.mode, CollisionMode::Auto);
    assert!(cfg.enabled);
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
