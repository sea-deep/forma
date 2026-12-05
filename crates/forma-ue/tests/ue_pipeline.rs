use forma_core::math::Vec3;
use forma_core::mesh::PolyMesh;
use forma_core::units::Unit;
use forma_core::Scene;
use forma_lang::{eval_script, Dialect};
use forma_ue::compile::{compile_mesh, compile_scene};
use forma_ue::glb::emit_glb_bytes;
use forma_ue::tangent::{compute_tangents, TriCornerInput};
use forma_ue::usda::emit_usda_string;
use forma_ue::verify::{verify_glb_bytes, verify_usda_str};
use forma_ue::{
    ColliderKind, CompiledAsset, CompiledCollider, CompiledLod, CompiledMaterial,
    CompiledPrimitive, ExportProfile, PivotMode, UeExportConfig, UvMode,
};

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

#[test]
fn deterministic_glb_and_usda_output() {
    let cfg = UeExportConfig::for_profile("flange", ExportProfile::Classic);

    let mut s1 = Scene::new();
    s1.strict_manifold = true;
    eval_script(&mut s1, Dialect::Pipe, FLANGE_SCRIPT).unwrap();
    let a1 = compile_scene(&s1, &cfg).unwrap();
    let glb1 = emit_glb_bytes(&a1, 0, true).unwrap();
    let usd1 = emit_usda_string(&a1).unwrap();

    let mut s2 = Scene::new();
    s2.strict_manifold = true;
    eval_script(&mut s2, Dialect::Pipe, FLANGE_SCRIPT).unwrap();
    let a2 = compile_scene(&s2, &cfg).unwrap();
    let glb2 = emit_glb_bytes(&a2, 0, true).unwrap();
    let usd2 = emit_usda_string(&a2).unwrap();

    assert_eq!(glb1, glb2, "GLB output must be byte-identical");
    assert_eq!(usd1, usd2, "USDA output must be byte-identical");
}

#[test]
fn glb_and_usda_pass_preflight_verify() {
    let mut cfg = UeExportConfig::for_profile("crate_part", ExportProfile::Classic);
    cfg.pivot = PivotMode::BottomCenter;

    let mut scene = Scene::new();
    scene.strict_manifold = true;
    eval_script(&mut scene, Dialect::Pipe, FLANGE_SCRIPT).unwrap();
    let asset = compile_scene(&scene, &cfg).unwrap();

    assert_eq!(asset.name, "SM_crate_part");
    assert!(
        asset.lods.len() >= 2,
        "expected multiple LODs in Classic profile"
    );
    assert!(!asset.colliders.is_empty());

    for lod in &asset.lods {
        let glb = emit_glb_bytes(&asset, lod.level, true).unwrap();
        let rep = verify_glb_bytes(&glb);
        assert!(
            rep.ok,
            "GLB LOD{} failed verify: {:?}",
            lod.level, rep.diagnostics
        );
    }

    let usda = emit_usda_string(&asset).unwrap();
    let urep = verify_usda_str(&usda);
    assert!(urep.ok, "USDA failed verify: {:?}", urep.diagnostics);
    assert!(usda.contains("variantSet \"LOD\""));
    assert!(usda.contains("PhysicsCollisionAPI"));
    assert!(usda.contains("primvars:st1"));
}

#[test]
fn box_fast_path_emits_ubx_collider() {
    let script = r#"
    units("m")
    crate = box(1.0, 1.0, 1.0, z0=0)
    "#;
    let cfg = UeExportConfig::for_profile("CubeCrate", ExportProfile::Nanite);
    let mut scene = Scene::new();
    scene.strict_manifold = true;
    eval_script(&mut scene, Dialect::Pipe, script).unwrap();
    let asset = compile_scene(&scene, &cfg).unwrap();

    assert_eq!(asset.colliders.len(), 1);
    assert_eq!(asset.colliders[0].kind, ColliderKind::BoxUbx);
    assert_eq!(asset.colliders[0].name, "UBX_SM_CubeCrate_00");
    assert_eq!(asset.colliders[0].positions.len(), 8);

    let glb = emit_glb_bytes(&asset, 0, true).unwrap();
    let rep = verify_glb_bytes(&glb);
    assert!(rep.ok, "UBX GLB failed verify: {:?}", rep.diagnostics);

    let usda = emit_usda_string(&asset).unwrap();
    let urep = verify_usda_str(&usda);
    assert!(urep.ok, "UBX USDA failed verify: {:?}", urep.diagnostics);
    assert!(usda.contains("def Mesh \"SM_CubeCrate\""));
    assert!(usda.contains("physics:collisionEnabled = true"));
    assert!(usda.contains("physics:approximation = \"none\""));

    let bad_usda = usda.replace(
        "physics:approximation = \"none\"",
        "physics:approximation = \"invalidApproximation\"",
    );
    let bad_rep = verify_usda_str(&bad_usda);
    assert!(
        !bad_rep.ok,
        "verify_usda_str should reject an invalid approximation"
    );
}

#[test]
fn scene_merge_flag_controls_multi_part_export() {
    let script = r#"
    units("m")
    left = box(1.0, 1.0, 1.0, at=(-2.0, 0.0, 0.0), z0=0.0) | mat("a", color=(0.8, 0.2, 0.2))
    right = box(1.0, 1.0, 1.0, at=(2.0, 0.0, 0.0), z0=0.0) | mat("b", color=(0.2, 0.8, 0.2))
    "#;
    let mut scene = Scene::new();
    scene.strict_manifold = true;
    eval_script(&mut scene, Dialect::Pipe, script).unwrap();

    let mut single_cfg = UeExportConfig::for_profile("Props", ExportProfile::Nanite);
    single_cfg.merge_scene = false;
    let single = compile_scene(&scene, &single_cfg).unwrap();
    assert_eq!(single.materials.len(), 1);
    assert_eq!(single.colliders.len(), 1);

    let merged_cfg = UeExportConfig::for_profile("Props", ExportProfile::Nanite);
    let merged = compile_scene(&scene, &merged_cfg).unwrap();
    assert_eq!(merged.materials.len(), 2);
    assert_eq!(merged.colliders.len(), 2);
}

#[test]
fn degenerate_uv_triangle_uses_orthonormal_fallback_tangent() {
    let corners = [
        TriCornerInput {
            pos: [0.0, 0.0, 0.0],
            norm: [0.0, 1.0, 0.0],
            uv0: [0.5, 0.5],
        },
        TriCornerInput {
            pos: [1.0, 0.0, 0.0],
            norm: [0.0, 1.0, 0.0],
            uv0: [0.5, 0.5],
        },
        TriCornerInput {
            pos: [0.0, 0.0, 1.0],
            norm: [0.0, 1.0, 0.0],
            uv0: [0.5, 0.5],
        },
    ];
    let tans = compute_tangents(&corners);
    assert_eq!(tans.len(), 3);
    for t in tans {
        let len = (t[0] * t[0] + t[1] * t[1] + t[2] * t[2]).sqrt();
        let dot = t[0] * 0.0 + t[1] * 1.0 + t[2] * 0.0;
        assert!(t.iter().all(|v| v.is_finite()));
        assert!((len - 1.0).abs() < 1e-4, "tangent not unit: {t:?}");
        assert!(dot.abs() < 1e-4, "tangent not orthogonal to normal: {t:?}");
        assert!((t[3].abs() - 1.0).abs() < 1e-4);
    }
}

#[test]
fn rotated_box_uses_tight_obb_and_thin_plate_is_padded() {
    let angled_script = r#"
    units("m")
    beam = box(2.0, 0.4, 0.4, rot=(0, 35, 0), z0=0.0)
    "#;
    let mut scene = Scene::new();
    scene.strict_manifold = true;
    eval_script(&mut scene, Dialect::Pipe, angled_script).unwrap();
    let cfg = UeExportConfig::for_profile("AngledBeam", ExportProfile::Nanite);
    let asset = compile_scene(&scene, &cfg).unwrap();
    assert_eq!(asset.colliders.len(), 1);
    assert_eq!(asset.colliders[0].kind, ColliderKind::ConvexUcx);
    assert_eq!(asset.colliders[0].positions.len(), 8);
    assert!(
        asset.colliders[0].concavity < 0.05,
        "OBB hull should fit rotated beam tightly: {}",
        asset.colliders[0].concavity
    );

    let thin_script = r#"
    units("mm")
    fin = box(200, 100, 2, z0=0)
    "#;
    let mut s2 = Scene::new();
    s2.strict_manifold = true;
    eval_script(&mut s2, Dialect::Pipe, thin_script).unwrap();
    let cfg2 = UeExportConfig::for_profile("ThinFin", ExportProfile::Nanite);
    let asset2 = compile_scene(&s2, &cfg2).unwrap();
    let glb = emit_glb_bytes(&asset2, 0, true).unwrap();
    let rep = verify_glb_bytes(&glb);
    assert!(
        rep.ok,
        "thin plate collider failed verify: {:?}",
        rep.diagnostics
    );
    assert!(
        !rep.diagnostics.iter().any(|d| d.code == "COLLIDER_SLIVER"),
        "expected >=1cm padding on thin collider: {:?}",
        rep.diagnostics
    );
}

#[test]
fn max_hull_verts_caps_high_poly_cylinder() {
    let script = r#"
    units("m")
    col = cyl(1.0, 2.0, z0=0.0, segs=48)
    "#;
    let mut scene = Scene::new();
    scene.strict_manifold = true;
    eval_script(&mut scene, Dialect::Pipe, script).unwrap();
    let mut cfg = UeExportConfig::for_profile("Column", ExportProfile::Nanite);
    cfg.collision.max_hull_verts = 16;
    let asset = compile_scene(&scene, &cfg).unwrap();
    assert_eq!(asset.colliders.len(), 1);
    assert!(
        asset.colliders[0].positions.len() <= 16,
        "expected <= 16 hull verts, got {}",
        asset.colliders[0].positions.len()
    );
    let rep = verify_glb_bytes(&emit_glb_bytes(&asset, 0, true).unwrap());
    assert!(rep.ok, "capped hull failed verify: {:?}", rep.diagnostics);
}

#[test]
fn malformed_glb_never_panics_and_reports_errors() {
    // OOB bufferView, huge count, and OOB index payloads must never panic
    let bad_json = br#"{"asset":{"version":"2.0"},"buffers":[{"byteLength":16}],"bufferViews":[{"buffer":0,"byteOffset":0,"byteLength":16}],"accessors":[{"bufferView":99,"componentType":5126,"count":999999999,"type":"VEC3"},{"bufferView":0,"componentType":5123,"count":3,"type":"SCALAR"}],"meshes":[{"name":"M","primitives":[{"attributes":{"POSITION":0},"indices":1}]}]}"#;
    let mut json = bad_json.to_vec();
    while (json.len() & 3) != 0 {
        json.push(b' ');
    }
    let bin = [0u8; 16];
    let total = (12 + 8 + json.len() + 8 + bin.len()) as u32;
    let mut glb = Vec::new();
    glb.extend_from_slice(&0x46546C67u32.to_le_bytes());
    glb.extend_from_slice(&2u32.to_le_bytes());
    glb.extend_from_slice(&total.to_le_bytes());
    glb.extend_from_slice(&(json.len() as u32).to_le_bytes());
    glb.extend_from_slice(&0x4E4F534Au32.to_le_bytes());
    glb.extend_from_slice(&json);
    glb.extend_from_slice(&(bin.len() as u32).to_le_bytes());
    glb.extend_from_slice(&0x004E4942u32.to_le_bytes());
    glb.extend_from_slice(&bin);
    let rep = verify_glb_bytes(&glb);
    assert!(!rep.ok);

    // Valid position accessor + OOB index on collider & UV1 mesh
    let oob_json = br#"{"asset":{"version":"2.0"},"buffers":[{"byteLength":64}],"bufferViews":[{"buffer":0,"byteOffset":0,"byteLength":36},{"buffer":0,"byteOffset":36,"byteLength":8},{"buffer":0,"byteOffset":44,"byteLength":16}],"accessors":[{"bufferView":0,"componentType":5126,"count":3,"type":"VEC3","min":[0,0,0],"max":[1,1,0]},{"bufferView":1,"componentType":5123,"count":3,"type":"SCALAR"},{"bufferView":2,"componentType":5126,"count":2,"type":"VEC2"}],"meshes":[{"name":"UCX_Bad","primitives":[{"attributes":{"POSITION":0},"indices":1}]},{"name":"MeshBadUV","primitives":[{"attributes":{"POSITION":0,"TEXCOORD_1":2},"indices":1}]}]}"#;
    let mut j2 = oob_json.to_vec();
    while (j2.len() & 3) != 0 {
        j2.push(b' ');
    }
    let mut b2 = [0u8; 64];
    b2[36..42].copy_from_slice(&[0, 0, 1, 0, 99, 0]); // index 99 >= 3
    let total2 = (12 + 8 + j2.len() + 8 + b2.len()) as u32;
    let mut glb2 = Vec::new();
    glb2.extend_from_slice(&0x46546C67u32.to_le_bytes());
    glb2.extend_from_slice(&2u32.to_le_bytes());
    glb2.extend_from_slice(&total2.to_le_bytes());
    glb2.extend_from_slice(&(j2.len() as u32).to_le_bytes());
    glb2.extend_from_slice(&0x4E4F534Au32.to_le_bytes());
    glb2.extend_from_slice(&j2);
    glb2.extend_from_slice(&(b2.len() as u32).to_le_bytes());
    glb2.extend_from_slice(&0x004E4942u32.to_le_bytes());
    glb2.extend_from_slice(&b2);
    let rep2 = verify_glb_bytes(&glb2);
    assert!(!rep2.ok);
    assert!(rep2.diagnostics.iter().any(|d| d.code == "GLB_IDX_OOB"));
}

#[test]
fn uv1_checker_catches_coincident_triangles_and_allows_shared_edges() {
    let mk_asset = |uv1_tris: Vec<[f32; 2]>| CompiledAsset {
        name: "SM_Test".into(),
        materials: vec![CompiledMaterial {
            name: "default".into(),
            color: [0.8, 0.8, 0.8, 1.0],
            metallic: 0.0,
            roughness: 0.5,
            ..Default::default()
        }],
        lods: vec![CompiledLod {
            level: 0,
            primitives: vec![CompiledPrimitive {
                mat_id: 0,
                positions: vec![
                    [0.0, 0.0, 0.0],
                    [1.0, 0.0, 0.0],
                    [0.0, 1.0, 0.0],
                    [1.0, 0.0, 0.0],
                    [1.0, 1.0, 0.0],
                    [0.0, 1.0, 0.0],
                ],
                normals: vec![[0.0, 0.0, 1.0]; 6],
                tangents: None,
                uv0: vec![[0.0, 0.0]; 6],
                uv1: Some(uv1_tris),
                indices: vec![0, 1, 2, 3, 4, 5],
            }],
        }],
        colliders: Vec::new(),

        diagnostics: Vec::new(),
    };

    // Shared edge quad: zero overlap
    let clean = mk_asset(vec![
        [0.1, 0.1],
        [0.9, 0.1],
        [0.1, 0.9],
        [0.9, 0.1],
        [0.9, 0.9],
        [0.1, 0.9],
    ]);
    let rep_clean = verify_glb_bytes(&emit_glb_bytes(&clean, 0, false).unwrap());
    assert!(
        !rep_clean
            .diagnostics
            .iter()
            .any(|d| d.code == "UV1_OVERLAP"),
        "shared edge false positive: {:?}",
        rep_clean.diagnostics
    );

    // 100% coincident overlapping triangles: must be caught
    let overlap = mk_asset(vec![
        [0.1, 0.1],
        [0.8, 0.1],
        [0.1, 0.8],
        [0.1, 0.1],
        [0.8, 0.1],
        [0.1, 0.8],
    ]);
    let rep_ov = verify_glb_bytes(&emit_glb_bytes(&overlap, 0, false).unwrap());
    assert!(
        rep_ov.diagnostics.iter().any(|d| d.code == "UV1_OVERLAP"),
        "coincident UV1 overlap missed: {:?}",
        rep_ov.diagnostics
    );
}

#[test]
fn empty_and_nan_meshes_return_err_without_panicking() {
    let cfg = UeExportConfig::for_profile("Bad", ExportProfile::Classic);
    let empty = PolyMesh::new();
    assert!(compile_mesh(&empty, Unit::Meter, &cfg).is_err());

    let mut nan_mesh = PolyMesh::new();
    let v0 = nan_mesh.add_vert(Vec3::new(f64::NAN, 0.0, 0.0));
    let v1 = nan_mesh.add_vert(Vec3::new(1.0, 0.0, 0.0));
    let v2 = nan_mesh.add_vert(Vec3::new(0.0, 1.0, 0.0));
    nan_mesh.add_face([v0, v1, v2].as_slice(), 0, None);
    assert!(compile_mesh(&nan_mesh, Unit::Meter, &cfg).is_err());

    // Zero-area triangle mesh produces zero valid LOD0 triangles -> Err, never panic
    let mut degen = PolyMesh::new();
    let a = degen.add_vert(Vec3::new(0.0, 0.0, 0.0));
    let b = degen.add_vert(Vec3::new(0.0, 0.0, 0.0));
    let c = degen.add_vert(Vec3::new(0.0, 0.0, 0.0));
    degen.add_face([a, b, c].as_slice(), 0, None);
    assert!(compile_mesh(&degen, Unit::Meter, &cfg).is_err());
}

#[test]
fn glb_u16_boundary_and_u32_fallback_prevent_0xffff_restart() {
    let mk_verts = |n: usize| -> CompiledAsset {
        let mut positions = Vec::with_capacity(n);
        for i in 0..n {
            positions.push([(i % 256) as f32 * 0.01, (i / 256) as f32 * 0.01, 0.0]);
        }
        let max_idx = (n - 1) as u32;
        positions[1] = [1.0, 0.0, 0.0];
        positions[2] = [0.0, 1.0, 0.0];
        positions[n - 1] = [0.0, 0.0, 1.0];
        CompiledAsset {
            name: "SM_Big".into(),
            materials: vec![CompiledMaterial {
                name: "m".into(),
                color: [0.5, 0.5, 0.5, 1.0],
                metallic: 0.0,
                roughness: 0.5,
                ..Default::default()
            }],
            lods: vec![CompiledLod {
                level: 0,
                primitives: vec![CompiledPrimitive {
                    mat_id: 0,
                    positions,
                    normals: vec![[0.0, 0.0, 1.0]; n],
                    tangents: None,
                    uv0: vec![[0.0, 0.0]; n],
                    uv1: None,
                    indices: vec![0, 2, 1, 0, 1, max_idx, 1, 2, max_idx, 2, 0, max_idx],
                }],
            }],
            colliders: Vec::new(),

            diagnostics: Vec::new(),
        }
    };

    let index_type = |bytes: &[u8]| {
        let len = u32::from_le_bytes(bytes[12..16].try_into().unwrap()) as usize;
        let gltf: serde_json::Value = serde_json::from_slice(&bytes[20..20 + len]).unwrap();
        let index = gltf["meshes"][0]["primitives"][0]["indices"]
            .as_u64()
            .unwrap();
        gltf["accessors"][index as usize]["componentType"]
            .as_u64()
            .unwrap()
    };

    // 65,535 verts (max index 65,534): allowed in u16 (5123), no 0xFFFF
    let glb_u16 = emit_glb_bytes(&mk_verts(65535), 0, false).unwrap();
    assert_eq!(index_type(&glb_u16), 5123);
    let rep_u16 = verify_glb_bytes(&glb_u16);
    assert!(
        rep_u16.ok,
        "65,535 vert GLB failed: {:?}",
        rep_u16.diagnostics
    );

    // 65,536 verts (max index 65,535): must promote to u32 (5125)
    let glb_u32 = emit_glb_bytes(&mk_verts(65536), 0, false).unwrap();
    assert_eq!(index_type(&glb_u32), 5125);
    let rep_u32 = verify_glb_bytes(&glb_u32);
    assert!(
        rep_u32.ok,
        "65,536 vert GLB failed: {:?}",
        rep_u32.diagnostics
    );
}

#[test]
fn mirrored_and_inward_wound_meshes_emit_outward_winding() {
    // 1. Scene scale(-1, 1, 1)
    let script = r#"
    units("m")
    part = box(1.0, 1.0, 1.0, z0=0.0) | scale(-1.0, 1.0, 1.0)
    "#;
    let mut scene = Scene::new();
    scene.strict_manifold = true;
    eval_script(&mut scene, Dialect::Pipe, script).unwrap();
    let cfg = UeExportConfig::for_profile("Mirrored", ExportProfile::Nanite);
    let a1 = compile_scene(&scene, &cfg).unwrap();
    let rep1 = verify_glb_bytes(&emit_glb_bytes(&a1, 0, true).unwrap());
    assert!(rep1.ok, "mirrored scene GLB failed: {:?}", rep1.diagnostics);

    // 2. Direct inward-wound PolyMesh
    let mut m = forma_core::primitives::make_box(1.0, 1.0, 1.0, 0);
    m.flip_winding();
    let a2 = compile_mesh(&m, Unit::Meter, &cfg).unwrap();
    assert!(a2.diagnostics.iter().any(|d| d.code == "INWARD_WINDING"));
    let p = &a2.lods[0].primitives[0];
    let mut vol6 = 0.0f64;
    for tri in p.indices.chunks_exact(3) {
        let a = p.positions[tri[0] as usize];
        let b = p.positions[tri[1] as usize];
        let c = p.positions[tri[2] as usize];
        vol6 += (a[0] as f64) * ((b[1] as f64) * (c[2] as f64) - (b[2] as f64) * (c[1] as f64))
            + (a[1] as f64) * ((b[2] as f64) * (c[0] as f64) - (b[0] as f64) * (c[2] as f64))
            + (a[2] as f64) * ((b[0] as f64) * (c[1] as f64) - (b[1] as f64) * (c[0] as f64));
    }
    assert!(
        vol6 > 0.5,
        "expected outward render volume after flip fix, got {vol6}"
    );
}

#[test]
fn special_names_and_per_prim_usda_validator() {
    let mut cfg = UeExportConfig::for_profile("123-part", ExportProfile::Classic);
    cfg.prefix_sm = false;

    let mut m = forma_core::primitives::make_box(1.0, 1.0, 1.0, 0);
    m.materials.push(forma_core::mesh::Material {
        name: "bad\"\n\x07mat".into(),
        color: [0.5, 0.5, 0.5, 1.0],
        metallic: 0.0,
        roughness: 0.5,
        ..Default::default()
    });
    let asset = compile_mesh(&m, Unit::Meter, &cfg).unwrap();
    let glb = emit_glb_bytes(&asset, 0, true).unwrap();
    let grep = verify_glb_bytes(&glb);
    assert!(grep.ok, "special-name GLB failed: {:?}", grep.diagnostics);

    let usda = emit_usda_string(&asset).unwrap();
    let urep = verify_usda_str(&usda);
    assert!(urep.ok, "special-name USDA failed: {:?}", urep.diagnostics);
    assert!(urep.render_tris > 0);

    // Per-prim validation rejects a second, open collider.
    let bad_second_collider = usda.replace(
        "    def Mesh \"Collision_00\" (",
        "    def Mesh \"Collision_Second\" (\n        prepend apiSchemas = [\"PhysicsCollisionAPI\", \"PhysicsMeshCollisionAPI\"]\n    )\n    {\n        uniform token purpose = \"guide\"\n        bool physics:collisionEnabled = true\n        uniform token physics:approximation = \"convexHull\"\n        uniform token subdivisionScheme = \"none\"\n        uniform token orientation = \"rightHanded\"\n        float3[] extent = [(0, 0, 0), (1, 1, 1)]\n        int[] faceVertexCounts = [3]\n        int[] faceVertexIndices = [0, 1, 2]\n        point3f[] points = [(0, 0, 0), (1, 0, 0), (0, 1, 0)]\n    }\n\n    def Mesh \"Collision_00\" (",
    );
    let brep = verify_usda_str(&bad_second_collider);
    assert!(
        !brep.ok,
        "verify_usda_str must reject second invalid collider"
    );
}

#[test]
fn large_box_uv_and_collinear_concave_ngon() {
    let mut m = PolyMesh::new();
    // Concave 7-gon with a collinear midpoint on bottom edge (0,0)->(1,0)->(2,0)
    let pts = [
        Vec3::new(0.0, 0.0, 0.0),
        Vec3::new(1.0, 0.0, 0.0),
        Vec3::new(2.0, 0.0, 0.0),
        Vec3::new(2.0, 2.0, 0.0),
        Vec3::new(1.0, 0.5, 0.0), // reflex notch
        Vec3::new(0.0, 2.0, 0.0),
    ];
    let bottom: Vec<_> = pts.iter().map(|&p| m.add_vert(p)).collect();
    let top: Vec<_> = pts.iter().map(|&p| m.add_vert(p + Vec3::Z)).collect();
    m.add_face(bottom.iter().rev().copied().collect::<Vec<_>>(), 0, None);
    m.add_face(top.clone(), 0, None);
    for i in 0..pts.len() {
        let next = (i + 1) % pts.len();
        m.add_face(
            [bottom[i], bottom[next], top[next], top[i]].as_slice(),
            0,
            None,
        );
    }
    let mut cfg = UeExportConfig::for_profile("Ngon", ExportProfile::Nanite);
    cfg.collision.enabled = false;
    let a = compile_mesh(&m, Unit::Meter, &cfg).unwrap();
    let rep = verify_glb_bytes(&emit_glb_bytes(&a, 0, false).unwrap());
    assert!(rep.ok, "concave n-gon GLB failed: {:?}", rep.diagnostics);

    // 30,000 m box with BoxProj UV: must not saturate i32 weld keys
    let big = forma_core::primitives::make_box(30_000.0, 10.0, 10.0, 0);
    let mut bcfg = UeExportConfig::for_profile("BigWall", ExportProfile::Nanite);
    bcfg.uv_mode = UvMode::BoxProj;
    bcfg.uv_units_per_meter = 1.0;
    let ba = compile_mesh(&big, Unit::Meter, &bcfg).unwrap();
    let uvs = &ba.lods[0].primitives[0].uv0;
    let min_u = uvs.iter().map(|u| u[0]).fold(f32::INFINITY, f32::min);
    let max_u = uvs.iter().map(|u| u[0]).fold(f32::NEG_INFINITY, f32::max);
    assert!(
        (max_u - min_u - 30_000.0).abs() < 1.0,
        "expected 30000 UV span, got {}",
        max_u - min_u
    );
}

#[test]
fn dropped_material_slot_in_lod_preserves_material_table_indices() {
    // Large mat 1 body + tiny mat 0 detail so decimate_mesh drops mat 0 at aggressive LOD
    let script = r#"
    units("m")
    tiny = box(0.05, 0.05, 0.05, at=(0.0, 0.0, 1.0)) | mat("tiny_a", color=(0.9, 0.1, 0.1))
    big = cyl(1.0, 2.0, z0=0.0, segs=24) | mat("big_b", color=(0.2, 0.5, 0.9))
    part = big | add(tiny)
    "#;
    let mut scene = Scene::new();
    scene.strict_manifold = true;
    eval_script(&mut scene, Dialect::Pipe, script).unwrap();

    let mut cfg = UeExportConfig::for_profile("MultiMat", ExportProfile::Classic);
    cfg.lods = vec![1.0, 0.1];
    let asset = compile_scene(&scene, &cfg).unwrap();
    assert!(asset.materials.len() >= 2);
    for lod in &asset.lods {
        let glb = emit_glb_bytes(&asset, lod.level, lod.level == 0).unwrap();
        let rep = verify_glb_bytes(&glb);
        assert!(
            rep.ok,
            "LOD{} GLB failed verify: {:?}",
            lod.level, rep.diagnostics
        );
        for p in &lod.primitives {
            assert!((p.mat_id as usize) < asset.materials.len());
        }
    }
    let usda = emit_usda_string(&asset).unwrap();
    let urep = verify_usda_str(&usda);
    assert!(
        urep.ok,
        "MultiMat USDA failed verify: {:?}",
        urep.diagnostics
    );
}

#[test]
fn box_proj_wall_uv_orientation_and_classic_lods() {
    let script = r#"
    units("m")
    wall = box(4.0, 0.3, 3.0, z0=0.0) | mat("brick", color=(0.7, 0.3, 0.2))
    "#;
    let mut scene = Scene::new();
    scene.strict_manifold = true;
    eval_script(&mut scene, Dialect::Pipe, script).unwrap();

    let mut cfg = UeExportConfig::for_profile("BrickWall", ExportProfile::Classic);
    cfg.uv_mode = UvMode::BoxProj;
    cfg.lods = vec![1.0, 0.5];
    let asset = compile_scene(&scene, &cfg).unwrap();
    assert_eq!(
        asset.lods.len(),
        1,
        "skip reduction below the 64-triangle floor"
    );

    // Check LOD0 wall orientation: glTF +V is downward so higher Y has smaller v
    let p0 = &asset.lods[0].primitives[0];
    let mut top_v = Vec::new();
    let mut bot_v = Vec::new();
    for i in 0..p0.positions.len() {
        if p0.normals[i][2].abs() > 0.9 {
            if p0.positions[i][1] > 2.9 {
                top_v.push(p0.uv0[i][1]);
            } else if p0.positions[i][1] < 0.1 {
                bot_v.push(p0.uv0[i][1]);
            }
        }
    }
    assert!(!top_v.is_empty() && !bot_v.is_empty());
    let avg_top_v = top_v.iter().sum::<f32>() / top_v.len() as f32;
    let avg_bot_v = bot_v.iter().sum::<f32>() / bot_v.len() as f32;
    assert!(
        avg_top_v < avg_bot_v,
        "expected glTF +V downward (top v {avg_top_v} < bottom v {avg_bot_v})"
    );

    // Check BoxProj preserves multi-metre UV0 spans.
    for lod in &asset.lods {
        let prim = &lod.primitives[0];
        let (mut min_u, mut max_u) = (f32::INFINITY, f32::NEG_INFINITY);
        let (mut min_v, mut max_v) = (f32::INFINITY, f32::NEG_INFINITY);
        for uv in &prim.uv0 {
            min_u = min_u.min(uv[0]);
            max_u = max_u.max(uv[0]);
            min_v = min_v.min(uv[1]);
            max_v = max_v.max(uv[1]);
        }
        assert!(
            max_u - min_u > 3.0 && max_v - min_v > 2.5,
            "LOD{} lost BoxProj world-scale UV span: u=[{min_u},{max_u}] v=[{min_v},{max_v}]",
            lod.level
        );
        let glb = emit_glb_bytes(&asset, lod.level, lod.level == 0).unwrap();
        let rep = verify_glb_bytes(&glb);
        assert!(
            rep.ok,
            "BrickWall LOD{} GLB failed verify: {:?}",
            lod.level, rep.diagnostics
        );
    }

    let usda = emit_usda_string(&asset).unwrap();
    let urep = verify_usda_str(&usda);
    assert!(
        urep.ok,
        "BrickWall USDA failed verify: {:?}",
        urep.diagnostics
    );
}

#[test]
fn verify_glb_catches_cross_material_uv1_overlap() {
    let prim0 = CompiledPrimitive {
        mat_id: 0,
        positions: vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
        normals: vec![[0.0, 0.0, 1.0]; 3],
        tangents: Some(vec![[1.0, 0.0, 0.0, 1.0]; 3]),
        uv0: vec![[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]],
        uv1: Some(vec![[0.1, 0.1], [0.8, 0.1], [0.1, 0.8]]),
        indices: vec![0, 1, 2],
    };
    let prim1 = CompiledPrimitive {
        mat_id: 1,
        positions: vec![[2.0, 0.0, 0.0], [3.0, 0.0, 0.0], [2.0, 1.0, 0.0]],
        normals: vec![[0.0, 0.0, 1.0]; 3],
        tangents: Some(vec![[1.0, 0.0, 0.0, 1.0]; 3]),
        uv0: vec![[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]],
        // Identical UV1 triangle on a second material slot -> must trigger UV1_OVERLAP
        uv1: Some(vec![[0.1, 0.1], [0.8, 0.1], [0.1, 0.8]]),
        indices: vec![0, 1, 2],
    };
    let asset = CompiledAsset {
        name: "SM_OverlapTest".into(),
        materials: vec![
            CompiledMaterial {
                name: "mat_a".into(),
                color: [0.5, 0.5, 0.5, 1.0],
                metallic: 0.0,
                roughness: 0.5,
                ..Default::default()
            },
            CompiledMaterial {
                name: "mat_b".into(),
                color: [0.6, 0.4, 0.4, 1.0],
                metallic: 0.0,
                roughness: 0.5,
                ..Default::default()
            },
        ],
        lods: vec![CompiledLod {
            level: 0,
            primitives: vec![prim0, prim1],
        }],
        colliders: Vec::new(),

        diagnostics: Vec::new(),
    };
    let glb = emit_glb_bytes(&asset, 0, false).unwrap();
    let rep = verify_glb_bytes(&glb);
    assert!(
        rep.diagnostics.iter().any(|d| d.code == "UV1_OVERLAP"),
        "expected UV1_OVERLAP across material primitives, got {:?}",
        rep.diagnostics
    );
}

#[test]
fn emitters_and_validator_reject_inconsistent_ir() {
    // 1. Out-of-range mat_id in PolyMesh must error in compile_mesh
    let mut bad_mesh = PolyMesh::new();
    let a = bad_mesh.add_vert(Vec3::new(0.0, 0.0, 0.0));
    let b = bad_mesh.add_vert(Vec3::new(1.0, 0.0, 0.0));
    let c = bad_mesh.add_vert(Vec3::new(0.0, 1.0, 0.0));
    let fi = bad_mesh.add_face([a, b, c].as_slice(), 0, None);
    bad_mesh.faces[fi].mat_id = 5;
    bad_mesh.materials.push(forma_core::Material::default());
    let cfg = UeExportConfig::for_profile("BadMat", ExportProfile::Nanite);
    assert!(compile_mesh(&bad_mesh, Unit::Meter, &cfg).is_err());

    // A closed solid supplies the baseline for the invalid IR mutations below.
    let base_cfg = UeExportConfig::for_profile("Materials", ExportProfile::Classic);
    let base_prim = compile_mesh(
        &forma_core::primitives::make_box(1.0, 1.0, 1.0, 0),
        Unit::Meter,
        &base_cfg,
    )
    .unwrap()
    .lods
    .remove(0)
    .primitives
    .remove(0);
    let base_asset = CompiledAsset {
        name: "Materials".into(),
        materials: vec![CompiledMaterial {
            name: "steel".into(),
            color: [0.5, 0.5, 0.5, 1.0],
            metallic: 0.9,
            roughness: 0.3,
            ..Default::default()
        }],
        lods: vec![CompiledLod {
            level: 0,
            primitives: vec![base_prim.clone()],
        }],
        colliders: vec![CompiledCollider {
            name: "UBX_Materials_00".into(),
            kind: ColliderKind::BoxUbx,
            positions: vec![
                [-0.5, 0.0, -0.5],
                [0.5, 0.0, -0.5],
                [0.5, 0.0, 0.5],
                [-0.5, 0.0, 0.5],
                [-0.5, 1.0, -0.5],
                [0.5, 1.0, -0.5],
                [0.5, 1.0, 0.5],
                [-0.5, 1.0, 0.5],
            ],
            indices: vec![
                0, 1, 2, 0, 2, 3, 4, 6, 5, 4, 7, 6, 0, 5, 1, 0, 4, 5, 1, 6, 2, 1, 5, 6, 2, 7, 3, 2,
                6, 7, 3, 4, 0, 3, 7, 4,
            ],
            concavity: 0.0,
        }],

        diagnostics: Vec::new(),
    };

    // Single-LOD name "Materials" must deduplicate against def Scope "Materials" in USDA
    let usda_mats = emit_usda_string(&base_asset).unwrap();
    assert!(
        usda_mats.contains("def Mesh \"Materials_01\""),
        "expected unique sibling def Mesh \"Materials_01\", got:\n{usda_mats}"
    );
    let urep = verify_usda_str(&usda_mats);
    assert!(
        urep.ok,
        "Materials_01 USDA failed verify: {:?}",
        urep.diagnostics
    );

    // Empty materials rejected
    let mut no_mats = base_asset.clone();
    no_mats.materials.clear();
    assert!(emit_glb_bytes(&no_mats, 0, false).is_err());
    assert!(emit_usda_string(&no_mats).is_err());

    // OOB prim.mat_id rejected
    let mut oob_mat = base_asset.clone();
    oob_mat.lods[0].primitives[0].mat_id = 3;
    assert!(emit_glb_bytes(&oob_mat, 0, false).is_err());
    assert!(emit_usda_string(&oob_mat).is_err());

    // Missing requested LOD rejected
    assert!(emit_glb_bytes(&base_asset, 7, false).is_err());

    // Empty collider rejected
    let mut empty_col = base_asset.clone();
    empty_col.colliders[0].positions.clear();
    assert!(emit_glb_bytes(&empty_col, 0, true).is_err());
    assert!(emit_usda_string(&empty_col).is_err());

    // Inconsistent UV1 presence across primitives in one LOD rejected
    let mut mixed_uv1 = base_asset.clone();
    mixed_uv1.materials.push(CompiledMaterial {
        name: "brass".into(),
        color: [0.8, 0.6, 0.2, 1.0],
        metallic: 0.9,
        roughness: 0.2,
        ..Default::default()
    });
    let mut second_prim = base_prim;
    second_prim.mat_id = 1;
    second_prim.uv1 = None;
    mixed_uv1.lods[0].primitives.push(second_prim);
    assert!(emit_glb_bytes(&mixed_uv1, 0, false).is_err());
    assert!(emit_usda_string(&mixed_uv1).is_err());

    // OOB render primitive index rejected by emit_glb_bytes directly
    let mut oob_idx = base_asset;
    oob_idx.lods[0].primitives[0].indices[2] = 99;
    assert!(emit_glb_bytes(&oob_idx, 0, false).is_err());

    // Empty material table with non-zero face.mat_id rejected by validate_mesh_inputs
    let mut no_mats_bad_id = PolyMesh::new();
    let v0 = no_mats_bad_id.add_vert(Vec3::new(0.0, 0.0, 0.0));
    let v1 = no_mats_bad_id.add_vert(Vec3::new(1.0, 0.0, 0.0));
    let v2 = no_mats_bad_id.add_vert(Vec3::new(0.0, 1.0, 0.0));
    let fidx = no_mats_bad_id.add_face([v0, v1, v2].as_slice(), 0, None);
    no_mats_bad_id.faces[fidx].mat_id = 1;
    assert!(compile_mesh(&no_mats_bad_id, Unit::Meter, &cfg).is_err());

    // Sub-quantization sliver (< 5e-6m edge, > 1e-24 area_sq) collapses cleanly without [v,v,w] triples
    let mut sliver = PolyMesh::new();
    let s0 = sliver.add_vert(Vec3::new(0.0, 0.0, 0.0));
    let s1 = sliver.add_vert(Vec3::new(1.0, 0.0, 0.0));
    let s2 = sliver.add_vert(Vec3::new(1.0, 1e-6, 0.0));
    sliver.add_face([s0, s1, s2].as_slice(), 0, None);
    assert!(compile_mesh(&sliver, Unit::Meter, &cfg).is_err());
}
