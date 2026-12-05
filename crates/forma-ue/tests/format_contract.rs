use forma_ue::glb::emit_glb_bytes;
use forma_ue::usda::emit_usda_string;
use forma_ue::verify::{
    verify_glb_bytes, verify_glb_with_options, verify_usda_str, verify_usda_with_options,
    VerifyOptions,
};
use forma_ue::{
    ColliderKind, CompiledAsset, CompiledCollider, CompiledLod, CompiledMaterial,
    CompiledPrimitive, CompiledSocket, DiagLevel, ExportProfile,
};
use std::path::Path;
use std::process::Command;

fn box_verts_and_indices(hx: f32, hy: f32, hz: f32, y_offset: f32) -> (Vec<[f32; 3]>, Vec<u32>) {
    let verts = vec![
        [-hx, y_offset, -hz],
        [hx, y_offset, -hz],
        [hx, y_offset, hz],
        [-hx, y_offset, hz],
        [-hx, y_offset + 2.0 * hy, -hz],
        [hx, y_offset + 2.0 * hy, -hz],
        [hx, y_offset + 2.0 * hy, hz],
        [-hx, y_offset + 2.0 * hy, hz],
    ];
    // Outward CCW in Y-up RH:
    // bottom (-Y), top (+Y), front (+Z), back (-Z), right (+X), left (-X)
    let indices = vec![
        0, 1, 2, 0, 2, 3, // -Y
        4, 6, 5, 4, 7, 6, // +Y
        3, 2, 6, 3, 6, 7, // +Z
        1, 0, 4, 1, 4, 5, // -Z
        2, 1, 5, 2, 5, 6, // +X
        0, 3, 7, 0, 7, 4, // -X
    ];
    (verts, indices)
}

fn make_box_render_prim(
    mat_id: u16,
    x_off: f32,
    alpha_uv1_offset: f32,
    with_uv1: bool,
    with_masks: bool,
) -> CompiledPrimitive {
    // 6 faces, 4 verts each = 24 verts so normals & UVs are clean and UV1 is non-overlapping
    let faces: [([f32; 3], [[f32; 3]; 4]); 6] = [
        (
            [0.0, 0.0, 1.0],
            [
                [-0.5, 0.0, 0.5],
                [0.5, 0.0, 0.5],
                [0.5, 1.0, 0.5],
                [-0.5, 1.0, 0.5],
            ],
        ),
        (
            [0.0, 0.0, -1.0],
            [
                [0.5, 0.0, -0.5],
                [-0.5, 0.0, -0.5],
                [-0.5, 1.0, -0.5],
                [0.5, 1.0, -0.5],
            ],
        ),
        (
            [1.0, 0.0, 0.0],
            [
                [0.5, 0.0, 0.5],
                [0.5, 0.0, -0.5],
                [0.5, 1.0, -0.5],
                [0.5, 1.0, 0.5],
            ],
        ),
        (
            [-1.0, 0.0, 0.0],
            [
                [-0.5, 0.0, -0.5],
                [-0.5, 0.0, 0.5],
                [-0.5, 1.0, 0.5],
                [-0.5, 1.0, -0.5],
            ],
        ),
        (
            [0.0, 1.0, 0.0],
            [
                [-0.5, 1.0, 0.5],
                [0.5, 1.0, 0.5],
                [0.5, 1.0, -0.5],
                [-0.5, 1.0, -0.5],
            ],
        ),
        (
            [0.0, -1.0, 0.0],
            [
                [-0.5, 0.0, -0.5],
                [0.5, 0.0, -0.5],
                [0.5, 0.0, 0.5],
                [-0.5, 0.0, 0.5],
            ],
        ),
    ];
    let mut positions = Vec::new();
    let mut normals = Vec::new();
    let mut tangents = Vec::new();
    let mut uv0 = Vec::new();
    let mut uv1 = if with_uv1 { Some(Vec::new()) } else { None };
    let mut colors = if with_masks { Some(Vec::new()) } else { None };
    let mut indices = Vec::new();

    for (fi, (n, quad)) in faces.iter().enumerate() {
        let base = positions.len() as u32;
        let t = if n[0].abs() < 0.9 {
            // Orthogonal tangent
            let raw = [1.0 - n[0] * n[0], -n[0] * n[1], -n[0] * n[2]];
            let l = (raw[0] * raw[0] + raw[1] * raw[1] + raw[2] * raw[2]).sqrt();
            [raw[0] / l, raw[1] / l, raw[2] / l, 1.0]
        } else {
            [0.0, 0.0, 1.0, 1.0]
        };
        // Pack 6 faces into a 3x2 grid inside [0.05, 0.95]^2 (and offset by material slot if needed)
        let col = (fi % 3) as f32;
        let row = (fi / 3) as f32;
        let u_base = 0.05 + col * 0.14 + alpha_uv1_offset;
        let v_base = 0.05 + row * 0.40;
        let uv_quad = [[0.0, 1.0], [1.0, 1.0], [1.0, 0.0], [0.0, 0.0]];
        let uv1_quad = [
            [u_base, v_base],
            [u_base + 0.10, v_base],
            [u_base + 0.10, v_base + 0.30],
            [u_base, v_base + 0.30],
        ];
        for ci in 0..4 {
            positions.push([quad[ci][0] + x_off, quad[ci][1], quad[ci][2]]);
            normals.push(*n);
            tangents.push(t);
            uv0.push(uv_quad[ci]);
            if let Some(ref mut u1) = uv1 {
                u1.push(uv1_quad[ci]);
            }
            if let Some(ref mut cs) = colors {
                cs.push([200, 100, 50, 255]);
            }
        }
        indices.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
    }

    CompiledPrimitive {
        mat_id,
        positions,
        normals,
        tangents: Some(tangents),
        uv0,
        uv1,
        colors,
        indices,
    }
}

fn make_sample_asset(
    alpha: f32,
    multi_lod: bool,
    with_uv1: bool,
    with_masks: bool,
) -> CompiledAsset {
    let (cpos, cind) = box_verts_and_indices(0.5, 0.5, 0.5, 0.0);
    let mut lods = vec![CompiledLod {
        level: 0,
        primitives: vec![make_box_render_prim(0, 0.0, 0.0, with_uv1, with_masks)],
    }];
    if multi_lod {
        lods.push(CompiledLod {
            level: 1,
            primitives: vec![make_box_render_prim(0, 0.0, 0.0, with_uv1, with_masks)],
        });
    }
    CompiledAsset {
        name: "SM_ContractBox".into(),
        materials: vec![CompiledMaterial {
            name: "glass_or_steel".into(),
            color: [0.3, 0.5, 0.7, alpha],
            metallic: 0.1,
            roughness: 0.4,
            ..Default::default()
        }],
        lods,
        colliders: vec![CompiledCollider {
            name: "UBX_SM_ContractBox_00".into(),
            kind: ColliderKind::BoxUbx,
            positions: cpos,
            indices: cind,
            concavity: 0.0,
        }],
        sockets: vec![CompiledSocket {
            name: "SOCKET_top".into(),
            translation: [0.0, 1.0, 0.0],
            rotation_xyzw: [0.0, 0.0, 0.0, 1.0],
        }],
        diagnostics: Vec::new(),
    }
}

#[test]
fn glb_and_usda_serialize_alpha_and_enforce_nanite_policy() {
    let translucent = make_sample_asset(0.45, true, true, true);

    // GLB: must emit alphaMode: "BLEND"
    let glb = emit_glb_bytes(&translucent, 0, true, true).unwrap();
    let json_len = u32::from_le_bytes(glb[12..16].try_into().unwrap()) as usize;
    let gltf: serde_json::Value = serde_json::from_slice(&glb[20..20 + json_len]).unwrap();
    assert_eq!(gltf["materials"][0]["alphaMode"], "BLEND");
    assert!(
        (gltf["materials"][0]["pbrMetallicRoughness"]["baseColorFactor"][3]
            .as_f64()
            .unwrap()
            - 0.45)
            .abs()
            < 1e-4
    );

    // USDA: must emit inputs:opacity = 0.45
    let usda = emit_usda_string(&translucent).unwrap();
    assert!(
        usda.contains("float inputs:opacity = 0.45"),
        "USDA:\n{usda}"
    );

    // Classic accepts translucent
    let classic_opts = VerifyOptions::for_profile(ExportProfile::Classic);
    let greport = verify_glb_with_options(&glb, &classic_opts);
    assert!(greport.ok, "Classic GLB failed: {:?}", greport.diagnostics);
    let ureport = verify_usda_with_options(&usda, &classic_opts);
    assert!(ureport.ok, "Classic USDA failed: {:?}", ureport.diagnostics);

    // Nanite rejects translucent
    let nanite_opts = VerifyOptions::for_profile(ExportProfile::Nanite);
    let gn = verify_glb_with_options(&glb, &nanite_opts);
    assert!(!gn.ok);
    assert!(gn
        .diagnostics
        .iter()
        .any(|d| d.code == "NANITE_TRANSLUCENT"));
    let un = verify_usda_with_options(&usda, &nanite_opts);
    assert!(!un.ok);
    assert!(un
        .diagnostics
        .iter()
        .any(|d| d.code == "NANITE_TRANSLUCENT"));

    // Opaque omits alphaMode: "BLEND" and passes Nanite
    let opaque = make_sample_asset(1.0, false, false, false);
    let glb_op = emit_glb_bytes(&opaque, 0, true, true).unwrap();
    let jlen_op = u32::from_le_bytes(glb_op[12..16].try_into().unwrap()) as usize;
    let gltf_op: serde_json::Value = serde_json::from_slice(&glb_op[20..20 + jlen_op]).unwrap();
    assert!(gltf_op["materials"][0].get("alphaMode").is_none());
    assert!(verify_glb_with_options(&glb_op, &nanite_opts).ok);
    let usda_op = emit_usda_string(&opaque).unwrap();
    assert!(usda_op.contains("float inputs:opacity = 1"));
    assert!(verify_usda_with_options(&usda_op, &nanite_opts).ok);
}

#[test]
fn usda_physics_api_and_name_independence_match_approved_spec() {
    let asset = make_sample_asset(1.0, true, true, false);
    let usda = emit_usda_string(&asset).unwrap();

    // Multi-LOD emits variantSet "LOD" with def Mesh "LOD0"/"LOD1" and name-independent Collision_00
    assert!(usda.contains("def Mesh \"LOD0\""));
    assert!(usda.contains("def Mesh \"LOD1\""));
    assert!(usda.contains("def Mesh \"Collision_00\""));
    assert!(!usda.contains("def Mesh \"UBX_"));
    assert!(!usda.contains("def Mesh \"UCX_"));
    assert!(usda.contains("subsetFamily:materialBind:familyType = \"partition\""));

    // Render mesh carries PhysicsCollisionAPI + collisionEnabled (without PhysicsMeshCollisionAPI)
    // so Unreal's USD Stage importer invokes CollectCustomCollisionShapes for sibling guide colliders.
    let render_block_start = usda.find("def Mesh \"LOD0\"").unwrap();
    let render_block_end =
        usda[render_block_start..].find("float3[] extent").unwrap() + render_block_start;
    let render_header = &usda[render_block_start..render_block_end];
    assert!(render_header.contains("PhysicsCollisionAPI"));
    assert!(render_header.contains("bool physics:collisionEnabled = true"));
    assert!(!render_header.contains("PhysicsMeshCollisionAPI"));

    // Disabling collision on the render mesh with PhysicsCollisionAPI must fail verification.
    let disabled_render = usda.replacen(
        "bool physics:collisionEnabled = true",
        "bool physics:collisionEnabled = false",
        2,
    );
    assert!(verify_usda_str(&disabled_render)
        .diagnostics
        .iter()
        .any(|d| d.code == "USD_COLLISION_DISABLED"));

    let rep = verify_usda_str(&usda);
    assert!(rep.ok, "emitted USDA failed verify: {:?}", rep.diagnostics);
    assert_eq!(rep.colliders, 1);
    assert_eq!(rep.render_tris, 12);

    // Custom hand-written USDA with non-standard names, multi-line arrays, comments, and convexHull approximation
    let custom_usda = r#"#usda 1.0
(
    defaultPrim = "CustomProp"
    upAxis = "Z"
    metersPerUnit = 0.01
)

# Leading comment
def Xform "CustomProp" (
    kind = "component"
    variants = {
        string LOD = "LOD0"
    }
    prepend variantSets = "LOD"
)
{
    def Scope "Materials"
    {
        def Material "M_Custom"
        {
            token outputs:surface.connect = </CustomProp/Materials/M_Custom/Preview.outputs:surface>
            def Shader "Preview"
            {
                uniform token info:id = "UsdPreviewSurface"
                color3f inputs:diffuseColor = (0.5, 0.5, 0.5)
                float inputs:metallic = 0.0
                float inputs:roughness = 0.5
                float inputs:opacity = 1.0
                token outputs:surface
            }
        }
    }

    variantSet "LOD" = {
        "LOD0" {
            def Mesh "ArbitraryRenderMeshName" (
                prepend apiSchemas = ["MaterialBindingAPI"]
            )
            {
                uniform token subdivisionScheme = "none"
                uniform token orientation = "rightHanded"
                uniform token subsetFamily:materialBind:familyType = "partition"
                float3[] extent = [(0, 0, 0), (100, 100, 100)]
                point3f[] points = [
                    (0, 0, 0), (100, 0, 0), (100, 100, 0), (0, 100, 0),
                    (0, 0, 100), (100, 0, 100), (100, 100, 100), (0, 100, 100)
                ]
                int[] faceVertexCounts = [3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3]
                int[] faceVertexIndices = [
                    0, 2, 1, 0, 3, 2,
                    4, 5, 6, 4, 6, 7,
                    3, 7, 6, 3, 6, 2,
                    0, 1, 5, 0, 5, 4,
                    1, 2, 6, 1, 6, 5,
                    0, 4, 7, 0, 7, 3
                ]
                normal3f[] normals = [
                    (0, 0, -1), (0, 0, -1), (0, 0, -1), (0, 0, -1), (0, 0, -1), (0, 0, -1),
                    (0, 0, 1), (0, 0, 1), (0, 0, 1), (0, 0, 1), (0, 0, 1), (0, 0, 1),
                    (0, 1, 0), (0, 1, 0), (0, 1, 0), (0, 1, 0), (0, 1, 0), (0, 1, 0),
                    (0, -1, 0), (0, -1, 0), (0, -1, 0), (0, -1, 0), (0, -1, 0), (0, -1, 0),
                    (1, 0, 0), (1, 0, 0), (1, 0, 0), (1, 0, 0), (1, 0, 0), (1, 0, 0),
                    (-1, 0, 0), (-1, 0, 0), (-1, 0, 0), (-1, 0, 0), (-1, 0, 0), (-1, 0, 0)
                ] (
                    interpolation = "faceVarying"
                )
                texCoord2f[] primvars:st = [
                    (0, 0), (1, 1), (1, 0), (0, 0), (0, 1), (1, 1),
                    (0, 0), (1, 0), (1, 1), (0, 0), (1, 1), (0, 1),
                    (0, 0), (1, 0), (1, 1), (0, 0), (1, 1), (0, 1),
                    (0, 0), (1, 0), (1, 1), (0, 0), (1, 1), (0, 1),
                    (0, 0), (1, 0), (1, 1), (0, 0), (1, 1), (0, 1),
                    (0, 0), (1, 0), (1, 1), (0, 0), (1, 1), (0, 1)
                ] (
                    interpolation = "faceVarying"
                )
                def GeomSubset "M_Custom_Faces" (
                    prepend apiSchemas = ["MaterialBindingAPI"]
                )
                {
                    uniform token elementType = "face"
                    uniform token familyName = "materialBind"
                    int[] indices = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11]
                    rel material:binding = </CustomProp/Materials/M_Custom>
                }
            }
        }
    }

    def Mesh "Hull_Alpha" (
        prepend apiSchemas = ["PhysicsCollisionAPI", "PhysicsMeshCollisionAPI"]
    )
    {
        uniform token purpose = "guide"
        uniform token subdivisionScheme = "none"
        uniform token orientation = "rightHanded"
        uniform token physics:approximation = "convexHull"
        bool physics:collisionEnabled = 1
        float3[] extent = [(0, 0, 0), (100, 100, 100)]
        point3f[] points = [(0, 0, 0), (100, 0, 0), (100, 100, 0), (0, 100, 0), (0, 0, 100), (100, 0, 100), (100, 100, 100), (0, 100, 100)]
        int[] faceVertexCounts = [3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3]
        int[] faceVertexIndices = [0, 2, 1, 0, 3, 2, 4, 5, 6, 4, 6, 7, 3, 7, 6, 3, 6, 2, 0, 1, 5, 0, 5, 4, 1, 2, 6, 1, 6, 5, 0, 4, 7, 0, 7, 3]
    }
}
"#;
    let custom_rep = verify_usda_str(custom_usda);
    assert!(
        custom_rep.ok,
        "custom name-independent USDA failed: {:?}",
        custom_rep.diagnostics
    );
    assert_eq!(custom_rep.render_tris, 12);
    assert_eq!(custom_rep.colliders, 1);

    // Bare UCX_ mesh without Physics APIs must fail!
    let bare_ucx = custom_usda
        .replace("def Mesh \"Hull_Alpha\" (\n        prepend apiSchemas = [\"PhysicsCollisionAPI\", \"PhysicsMeshCollisionAPI\"]\n    )", "def Mesh \"UCX_Fake\"")
        .replace("uniform token purpose = \"guide\"\n", "")
        .replace("bool physics:collisionEnabled = 1\n", "")
        .replace("uniform token physics:approximation = \"convexHull\"\n", "");
    let bare_rep = verify_usda_str(&bare_ucx);
    assert!(!bare_rep.ok);
    assert!(bare_rep
        .diagnostics
        .iter()
        .any(|d| d.code == "USD_COLLIDER_API"));

    // Invalid physics:approximation token must fail
    let bad_approx = custom_usda.replace("\"convexHull\"", "\"bogusApprox\"");
    assert!(!verify_usda_str(&bad_approx).ok);

    // Missing subsetFamily:materialBind:familyType must fail
    let bad_subset = custom_usda.replace(
        "uniform token subsetFamily:materialBind:familyType = \"partition\"",
        "",
    );
    let bad_sub_rep = verify_usda_str(&bad_subset);
    assert!(!bad_sub_rep.ok);
    assert!(bad_sub_rep
        .diagnostics
        .iter()
        .any(|d| d.code == "USD_SUBSET_FAMILY_TYPE"));
}

#[test]
fn verifier_options_enforce_policies_hulls_grid_and_budgets() {
    let asset = make_sample_asset(1.0, false, false, false);
    let glb = emit_glb_bytes(&asset, 0, true, false).unwrap();
    let usda = emit_usda_string(&asset).unwrap();

    // Missing UV1 fails Classic profile
    let classic = VerifyOptions::for_profile(ExportProfile::Classic);
    let gc = verify_glb_with_options(&glb, &classic);
    assert!(!gc.ok);
    assert!(gc.diagnostics.iter().any(|d| d.code == "UV1_MISSING"));
    let uc = verify_usda_with_options(&usda, &classic);
    assert!(!uc.ok);
    assert!(uc.diagnostics.iter().any(|d| d.code == "UV1_MISSING"));

    // Missing collision fails when require_collision = true
    let glb_nocoll = emit_glb_bytes(&asset, 0, false, false).unwrap();
    let mut no_coll_asset = asset;
    no_coll_asset.colliders.clear();
    let usda_nocoll = emit_usda_string(&no_coll_asset).unwrap();
    let req_opts = VerifyOptions {
        require_collision: true,
        ..VerifyOptions::default()
    };
    assert!(verify_glb_with_options(&glb_nocoll, &req_opts)
        .diagnostics
        .iter()
        .any(|d| d.code == "MISSING_COLLISION"));
    assert!(verify_usda_with_options(&usda_nocoll, &req_opts)
        .diagnostics
        .iter()
        .any(|d| d.code == "MISSING_COLLISION"));

    // Grid check: box is centered at [-50..50] cm with size 100cm -> min is -50, fails 100cm grid in strict mode
    let grid_warn = VerifyOptions {
        grid_cm: Some(100.0),
        ..VerifyOptions::default()
    };
    let gw = verify_glb_with_options(&glb, &grid_warn);
    assert!(gw.ok);
    assert!(gw
        .diagnostics
        .iter()
        .any(|d| d.code == "GRID_SNAP_MISMATCH" && d.level == DiagLevel::Warn));

    let grid_strict = VerifyOptions {
        strict: true,
        ..grid_warn
    };
    assert!(!verify_glb_with_options(&glb, &grid_strict).ok);
    assert!(!verify_usda_with_options(&usda, &grid_strict).ok);

    // 50 cm grid passes because min=-50 and size=100 are multiples of 50
    let grid_50 = VerifyOptions {
        strict: true,
        grid_cm: Some(50.0),
        ..VerifyOptions::default()
    };
    assert!(
        verify_glb_with_options(&glb, &grid_50).ok,
        "{:?}",
        verify_glb_with_options(&glb, &grid_50).diagnostics
    );
    assert!(
        verify_usda_with_options(&usda, &grid_50).ok,
        "{:?}",
        verify_usda_with_options(&usda, &grid_50).diagnostics
    );

    // Hull vertex budget enforcement
    let tight_verts = VerifyOptions {
        max_hull_verts: 4,
        ..VerifyOptions::default()
    };
    assert!(verify_glb_with_options(&glb, &tight_verts)
        .diagnostics
        .iter()
        .any(|d| d.code == "CHAOS_HULL_VERTS"));
    assert!(verify_usda_with_options(&usda, &tight_verts)
        .diagnostics
        .iter()
        .any(|d| d.code == "CHAOS_HULL_VERTS"));

    // Material budget enforcement
    let zero_mats = VerifyOptions {
        max_materials: 0,
        strict: true,
        ..VerifyOptions::default()
    };
    assert!(verify_glb_with_options(&glb, &zero_mats)
        .diagnostics
        .iter()
        .any(|d| d.code == "MATERIAL_BUDGET"));
    assert!(verify_usda_with_options(&usda, &zero_mats)
        .diagnostics
        .iter()
        .any(|d| d.code == "MATERIAL_BUDGET"));
}

#[test]
fn glb_and_usda_reject_open_and_inward_colliders() {
    let mut bad_col_asset = make_sample_asset(1.0, false, true, false);
    // Drop 2 triangles from the box collider -> open shell!
    bad_col_asset.colliders[0].indices.truncate(30);
    let glb_open = emit_glb_bytes(&bad_col_asset, 0, true, false).unwrap();
    let usda_open = emit_usda_string(&bad_col_asset).unwrap();
    assert!(verify_glb_bytes(&glb_open)
        .diagnostics
        .iter()
        .any(|d| d.code == "COLLIDER_NOT_CLOSED"));
    assert!(verify_usda_str(&usda_open)
        .diagnostics
        .iter()
        .any(|d| d.code == "COLLIDER_NOT_CLOSED"));

    // Flip winding of collider -> inward volume!
    let mut flipped_asset = make_sample_asset(1.0, false, true, false);
    for tri in flipped_asset.colliders[0].indices.chunks_exact_mut(3) {
        tri.swap(1, 2);
    }
    let glb_flip = emit_glb_bytes(&flipped_asset, 0, true, false).unwrap();
    let usda_flip = emit_usda_string(&flipped_asset).unwrap();
    assert!(verify_glb_bytes(&glb_flip)
        .diagnostics
        .iter()
        .any(|d| d.code == "COLLIDER_WINDING"));
    assert!(verify_usda_str(&usda_flip)
        .diagnostics
        .iter()
        .any(|d| d.code == "COLLIDER_WINDING"));
}

#[test]
fn emitted_usda_passes_system_usdchecker_when_installed() {
    let checker = Path::new("/usr/bin/usdchecker");
    if !checker.exists() {
        return;
    }

    let work = std::env::temp_dir().join(format!("forma_ue_usdchecker_{}", std::process::id()));
    std::fs::create_dir_all(&work).unwrap();

    // Multi-LOD, multi-material, translucent alpha, UV1, vertex masks, sockets, and colliders
    let (cpos, cind) = box_verts_and_indices(1.0, 0.5, 0.5, 0.0);
    let asset = CompiledAsset {
        name: "SM_UsdCheckerKit".into(),
        materials: vec![
            CompiledMaterial {
                name: "M_Steel".into(),
                color: [0.55, 0.65, 0.78, 1.0],
                metallic: 0.9,
                roughness: 0.25,
                ..Default::default()
            },
            CompiledMaterial {
                name: "M_Glass".into(),
                color: [0.7, 0.85, 0.95, 0.35],
                metallic: 0.0,
                roughness: 0.1,
                ..Default::default()
            },
        ],
        lods: vec![
            CompiledLod {
                level: 0,
                primitives: vec![
                    make_box_render_prim(0, -0.6, 0.0, true, true),
                    make_box_render_prim(1, 0.6, 0.45, true, true),
                ],
            },
            CompiledLod {
                level: 1,
                primitives: vec![
                    make_box_render_prim(0, -0.6, 0.0, true, true),
                    make_box_render_prim(1, 0.6, 0.45, true, true),
                ],
            },
        ],
        colliders: vec![CompiledCollider {
            name: "UBX_SM_UsdCheckerKit_00".into(),
            kind: ColliderKind::BoxUbx,
            positions: cpos,
            indices: cind,
            concavity: 0.0,
        }],
        sockets: vec![CompiledSocket {
            name: "SOCKET_top".into(),
            translation: [0.0, 1.0, 0.0],
            rotation_xyzw: [0.0, 0.0, 0.0, 1.0],
        }],
        diagnostics: Vec::new(),
    };

    let usda = emit_usda_string(&asset).unwrap();
    let usda_path = work.join("multi.usda");
    std::fs::write(&usda_path, &usda).unwrap();

    let out = Command::new(checker)
        .args(["-v", "--arkit", usda_path.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "usdchecker failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );

    let rep = verify_usda_with_options(&usda, &VerifyOptions::for_profile(ExportProfile::Classic));
    assert!(
        rep.ok,
        "verify_usda_with_options failed: {:?}",
        rep.diagnostics
    );

    // Also verify single-LOD USDA with usdchecker
    let single_asset = make_sample_asset(1.0, false, true, false);
    let single_usda = emit_usda_string(&single_asset).unwrap();
    let single_path = work.join("single.usda");
    std::fs::write(&single_path, &single_usda).unwrap();
    let out_single = Command::new(checker)
        .args(["-v", "--arkit", single_path.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(
        out_single.status.success(),
        "single-LOD usdchecker failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&out_single.stdout),
        String::from_utf8_lossy(&out_single.stderr)
    );

    let _ = std::fs::remove_dir_all(&work);
}

#[test]
fn glb_and_usda_reject_bad_transforms_alpha_mode_and_nonconvex_hulls() {
    // 1. GLB alphaMode mismatch & non-identity scale & root translation
    let asset = make_sample_asset(0.5, false, true, true);
    let glb = emit_glb_bytes(&asset, 0, true, true).unwrap();
    let json_len = u32::from_le_bytes(glb[12..16].try_into().unwrap()) as usize;
    let mut gltf: serde_json::Value = serde_json::from_slice(&glb[20..20 + json_len]).unwrap();
    let bin = &glb[20 + json_len + 8..];

    let rebuild_glb = |g: &serde_json::Value| -> Vec<u8> {
        let mut jb = serde_json::to_vec(g).unwrap();
        while (jb.len() & 3) != 0 {
            jb.push(b' ');
        }
        let total = (12 + 8 + jb.len() + 8 + bin.len()) as u32;
        let mut out = Vec::new();
        out.extend_from_slice(&0x46546C67u32.to_le_bytes());
        out.extend_from_slice(&2u32.to_le_bytes());
        out.extend_from_slice(&total.to_le_bytes());
        out.extend_from_slice(&(jb.len() as u32).to_le_bytes());
        out.extend_from_slice(&0x4E4F534Au32.to_le_bytes());
        out.extend_from_slice(&jb);
        out.extend_from_slice(&(bin.len() as u32).to_le_bytes());
        out.extend_from_slice(&0x004E4942u32.to_le_bytes());
        out.extend_from_slice(bin);
        out
    };

    // alphaMode: "OPAQUE" with alpha 0.5 -> GLB_ALPHA_MODE_MISMATCH
    gltf["materials"][0]["alphaMode"] = serde_json::json!("OPAQUE");
    assert!(verify_glb_bytes(&rebuild_glb(&gltf))
        .diagnostics
        .iter()
        .any(|d| d.code == "GLB_ALPHA_MODE_MISMATCH"));
    gltf["materials"][0]["alphaMode"] = serde_json::json!("BLEND");

    // Non-identity node scale -> GLB_NON_IDENTITY_SCALE
    gltf["nodes"][0]["scale"] = serde_json::json!([2.0, 1.0, 1.0]);
    assert!(verify_glb_bytes(&rebuild_glb(&gltf))
        .diagnostics
        .iter()
        .any(|d| d.code == "GLB_NON_IDENTITY_SCALE"));
    gltf["nodes"][0].as_object_mut().unwrap().remove("scale");

    // Root non-zero translation -> GLB_ROOT_TRANSFORM
    gltf["nodes"][0]["translation"] = serde_json::json!([1.0, 0.0, 0.0]);
    assert!(verify_glb_bytes(&rebuild_glb(&gltf))
        .diagnostics
        .iter()
        .any(|d| d.code == "GLB_ROOT_TRANSFORM"));

    // 2. Non-convex collider (indented star/diamond box) rejected in both GLB and USDA
    let mut nonconvex_asset = make_sample_asset(1.0, false, true, false);
    // Push vertex 4 inward toward center -> concave dimple!
    nonconvex_asset.colliders[0].positions[4] = [0.0, 0.5, 0.0];
    let glb_nc = emit_glb_bytes(&nonconvex_asset, 0, true, false).unwrap();
    let usda_nc = emit_usda_string(&nonconvex_asset).unwrap();
    assert!(verify_glb_bytes(&glb_nc)
        .diagnostics
        .iter()
        .any(|d| d.code == "COLLIDER_NONCONVEX"));
    assert!(verify_usda_str(&usda_nc)
        .diagnostics
        .iter()
        .any(|d| d.code == "COLLIDER_NONCONVEX"));

    // 3. USDA collider inside LOD variantSet, disabled collision, and non-identity xformOp:scale
    let multi = make_sample_asset(1.0, true, true, false);
    let usda_multi = emit_usda_string(&multi).unwrap();
    let disabled = usda_multi.replace(
        "bool physics:collisionEnabled = true",
        "bool physics:collisionEnabled = false",
    );
    assert!(verify_usda_str(&disabled)
        .diagnostics
        .iter()
        .any(|d| d.code == "USD_COLLISION_DISABLED"));

    let bad_scale = usda_multi.replace(
        "    def Scope \"Materials\"",
        "    double3 xformOp:scale = (2, 1, 1)\n    def Scope \"Materials\"",
    );
    assert!(verify_usda_str(&bad_scale)
        .diagnostics
        .iter()
        .any(|d| d.code == "USD_NON_IDENTITY_SCALE"));
}

fn rebuild_glb_bytes(gltf: &serde_json::Value, bin: &[u8]) -> Vec<u8> {
    let mut jb = serde_json::to_vec(gltf).expect("serialize GLB test JSON");
    while (jb.len() & 3) != 0 {
        jb.push(b' ');
    }
    let mut bin_padded = bin.to_vec();
    while (bin_padded.len() & 3) != 0 {
        bin_padded.push(0);
    }
    let total = (12 + 8 + jb.len() + 8 + bin_padded.len()) as u32;
    let mut out = Vec::new();
    out.extend_from_slice(&0x46546C67u32.to_le_bytes());
    out.extend_from_slice(&2u32.to_le_bytes());
    out.extend_from_slice(&total.to_le_bytes());
    out.extend_from_slice(&(jb.len() as u32).to_le_bytes());
    out.extend_from_slice(&0x4E4F534Au32.to_le_bytes());
    out.extend_from_slice(&jb);
    out.extend_from_slice(&(bin_padded.len() as u32).to_le_bytes());
    out.extend_from_slice(&0x004E4942u32.to_le_bytes());
    out.extend_from_slice(&bin_padded);
    out
}

#[test]
fn uv1_overlap_and_degenerate_are_errors_even_without_named_profile() {
    // 1. Overlapping UV1 on a closed solid must fail verify_glb_bytes / verify_usda_str (profile=None)
    let mut overlap_asset = make_sample_asset(1.0, false, true, false);
    {
        let uv1 = overlap_asset.lods[0].primitives[0].uv1.as_mut().unwrap();
        // Copy face 0's UV1 rect onto face 1 -> 100% overlap
        for i in 0..4 {
            uv1[4 + i] = uv1[i];
        }
    }
    let glb_ov = emit_glb_bytes(&overlap_asset, 0, true, false).unwrap();
    let usda_ov = emit_usda_string(&overlap_asset).unwrap();
    let g_ov = verify_glb_bytes(&glb_ov);
    assert!(
        !g_ov.ok,
        "overlapping UV1 must fail even with no profile: {:?}",
        g_ov.diagnostics
    );
    assert!(g_ov
        .diagnostics
        .iter()
        .any(|d| d.code == "UV1_OVERLAP" && d.level == DiagLevel::Error));
    let u_ov = verify_usda_str(&usda_ov);
    assert!(
        !u_ov.ok,
        "overlapping UV1 USDA must fail even with no profile: {:?}",
        u_ov.diagnostics
    );
    assert!(u_ov
        .diagnostics
        .iter()
        .any(|d| d.code == "UV1_OVERLAP" && d.level == DiagLevel::Error));

    // Also fails Nanite profile when UV1 is present
    let nanite = VerifyOptions::for_profile(ExportProfile::Nanite);
    assert!(!verify_glb_with_options(&glb_ov, &nanite).ok);
    assert!(!verify_usda_with_options(&usda_ov, &nanite).ok);

    // 2. Degenerate (zero-area / collapsed) UV1 triangle must fail without profile
    let mut degen_asset = make_sample_asset(1.0, false, true, false);
    {
        let uv1 = degen_asset.lods[0].primitives[0].uv1.as_mut().unwrap();
        uv1[1] = uv1[0];
        uv1[2] = uv1[0];
    }
    let glb_deg = emit_glb_bytes(&degen_asset, 0, true, false).unwrap();
    let usda_deg = emit_usda_string(&degen_asset).unwrap();
    let g_deg = verify_glb_bytes(&glb_deg);
    assert!(
        !g_deg.ok,
        "degenerate UV1 must fail without profile: {:?}",
        g_deg.diagnostics
    );
    assert!(g_deg
        .diagnostics
        .iter()
        .any(|d| d.code == "UV1_DEGENERATE" && d.level == DiagLevel::Error));
    let u_deg = verify_usda_str(&usda_deg);
    assert!(
        !u_deg.ok,
        "degenerate UV1 USDA must fail without profile: {:?}",
        u_deg.diagnostics
    );
    assert!(u_deg
        .diagnostics
        .iter()
        .any(|d| d.code == "UV1_DEGENERATE" && d.level == DiagLevel::Error));
}

#[test]
fn glb_rejects_orphan_meshes_as_errors() {
    let asset = make_sample_asset(1.0, false, true, false);
    let glb = emit_glb_bytes(&asset, 0, true, false).unwrap();
    let json_len = u32::from_le_bytes(glb[12..16].try_into().unwrap()) as usize;
    let gltf_orig: serde_json::Value = serde_json::from_slice(&glb[20..20 + json_len]).unwrap();
    let bin = &glb[20 + json_len + 8..];

    // 1. Extra mesh in `meshes` not referenced by any node -> GLB_ORPHAN_MESH Error
    let mut gltf_extra = gltf_orig.clone();
    let dup_mesh = gltf_extra["meshes"][0].clone();
    gltf_extra["meshes"].as_array_mut().unwrap().push(dup_mesh);
    let rep_extra = verify_glb_bytes(&rebuild_glb_bytes(&gltf_extra, bin));
    assert!(!rep_extra.ok);
    assert!(rep_extra
        .diagnostics
        .iter()
        .any(|d| d.code == "GLB_ORPHAN_MESH" && d.level == DiagLevel::Error));

    // 2. Mesh referenced only by a node outside scenes[0].nodes -> GLB_ORPHAN_MESH Error
    let mut gltf_detached = gltf_orig.clone();
    gltf_detached["scenes"][0]["nodes"] = serde_json::json!([1]); // omits node 0 (render mesh)
    let rep_detached = verify_glb_bytes(&rebuild_glb_bytes(&gltf_detached, bin));
    assert!(!rep_detached.ok);
    assert!(rep_detached
        .diagnostics
        .iter()
        .any(|d| d.code == "GLB_ORPHAN_MESH" && d.level == DiagLevel::Error));

    // 3. Empty `nodes` array with meshes present -> GLB_ORPHAN_MESH Error
    let mut gltf_nonodes = gltf_orig;
    gltf_nonodes["nodes"] = serde_json::json!([]);
    gltf_nonodes["scenes"][0]["nodes"] = serde_json::json!([]);
    let rep_nonodes = verify_glb_bytes(&rebuild_glb_bytes(&gltf_nonodes, bin));
    assert!(!rep_nonodes.ok);
    assert!(rep_nonodes
        .diagnostics
        .iter()
        .any(|d| d.code == "GLB_ORPHAN_MESH" && d.level == DiagLevel::Error));
}

#[test]
fn render_meshes_reject_boundaries_and_inconsistent_winding_while_allowing_touching_closed_shells()
{
    // 1. Open boundary render mesh (cube missing last 2 triangles) fails GLB & USDA
    let mut open_asset = make_sample_asset(1.0, false, true, false);
    open_asset.lods[0].primitives[0].indices.truncate(30);
    let glb_open = emit_glb_bytes(&open_asset, 0, true, false).unwrap();
    let usda_open = emit_usda_string(&open_asset).unwrap();
    let rep_go = verify_glb_bytes(&glb_open);
    assert!(!rep_open_ok(&rep_go, "RENDER_NOT_CLOSED"));
    let rep_uo = verify_usda_str(&usda_open);
    assert!(!rep_open_ok(&rep_uo, "RENDER_NOT_CLOSED"));

    // 2. Single flipped face (inconsistent winding) fails GLB & USDA
    let mut bad_wind = make_sample_asset(1.0, false, true, false);
    bad_wind.lods[0].primitives[0].indices.swap(1, 2);
    let rep_gw = verify_glb_bytes(&emit_glb_bytes(&bad_wind, 0, true, false).unwrap());
    assert!(!rep_open_ok(&rep_gw, "RENDER_WINDING"));
    let rep_uw = verify_usda_str(&emit_usda_string(&bad_wind).unwrap());
    assert!(!rep_open_ok(&rep_uw, "RENDER_WINDING"));

    // 3. Wholly inverted (inward-wound) render mesh fails GLB & USDA
    let mut inward = make_sample_asset(1.0, false, true, false);
    for tri in inward.lods[0].primitives[0].indices.chunks_exact_mut(3) {
        tri.swap(1, 2);
    }
    let rep_gi = verify_glb_bytes(&emit_glb_bytes(&inward, 0, true, false).unwrap());
    assert!(!rep_open_ok(&rep_gi, "RENDER_WINDING"));
    let rep_ui = verify_usda_str(&emit_usda_string(&inward).unwrap());
    assert!(!rep_open_ok(&rep_ui, "RENDER_WINDING"));

    // 4. Valid non-boolean merging of touching closed shells:
    //    (a) Coplanar face-touching boxes with different materials
    //    (b) Edge-touching boxes (parallel incidence multiplicity fwd=2, bwd=2)
    //    (c) Vertex-touching boxes
    for script in [
        "units(\"m\")\na = box(1, 1, 1, at=(-0.5, 0, 0), z0=0) | mat(\"a\")\nb = box(1, 1, 1, at=(0.5, 0, 0), z0=0) | mat(\"b\")\n",
        "units(\"m\")\na = box(1, 1, 1, at=(-0.5, -0.5, 0), z0=0) | mat(\"a\")\nb = box(1, 1, 1, at=(0.5, 0.5, 0), z0=0) | mat(\"b\")\n",
        "units(\"m\")\na = box(1, 1, 1, at=(-0.5, -0.5, 0), z0=0) | mat(\"a\")\nb = box(1, 1, 1, at=(0.5, 0.5, 1), z0=1) | mat(\"b\")\n",
    ] {
        let mut scene = forma_core::Scene::new();
        scene.strict_manifold = true;
        forma_lang::eval_script(&mut scene, forma_lang::Dialect::Pipe, script).unwrap();
        let cfg = forma_ue::UeExportConfig::for_profile("Touching", ExportProfile::Classic);
        let merged = forma_ue::compile::compile_scene(&scene, &cfg).unwrap();
        let glb = emit_glb_bytes(&merged, 0, true, false).unwrap();
        let usda = emit_usda_string(&merged).unwrap();
        let opts = VerifyOptions::for_profile(ExportProfile::Classic);
        let rg = verify_glb_with_options(&glb, &opts);
        assert!(rg.ok, "touching closed shells GLB failed: {:?}", rg.diagnostics);
        let ru = verify_usda_with_options(&usda, &opts);
        assert!(ru.ok, "touching closed shells USDA failed: {:?}", ru.diagnostics);
    }

    // 5. Hollow solid with interior cavity (outer +8, inner -1) passes without false positive
    let hollow_script = "units(\"m\")\nh = box(2, 2, 2, z0=0) | cut(box(1, 1, 1, at=(0, 0, 1)))\n";
    let mut hscene = forma_core::Scene::new();
    hscene.strict_manifold = true;
    forma_lang::eval_script(&mut hscene, forma_lang::Dialect::Pipe, hollow_script).unwrap();
    let hcfg = forma_ue::UeExportConfig::for_profile("Hollow", ExportProfile::Nanite);
    let hasset = forma_ue::compile::compile_scene(&hscene, &hcfg).unwrap();
    let nopts = VerifyOptions::for_profile(ExportProfile::Nanite);
    let hrg = verify_glb_with_options(&emit_glb_bytes(&hasset, 0, true, false).unwrap(), &nopts);
    assert!(hrg.ok, "hollow solid GLB failed: {:?}", hrg.diagnostics);
    let hru = verify_usda_with_options(&emit_usda_string(&hasset).unwrap(), &nopts);
    assert!(hru.ok, "hollow solid USDA failed: {:?}", hru.diagnostics);
}

fn rep_open_ok(rep: &forma_ue::verify::VerifyReport, expected_code: &str) -> bool {
    rep.ok
        || !rep
            .diagnostics
            .iter()
            .any(|d| d.code == expected_code && d.level == DiagLevel::Error)
}

#[test]
fn glb_verifier_never_panics_on_arbitrary_offsets_counts_or_0xffff_indices() {
    // 1. Huge json_len / bin_len near u32::MAX (must not overflow or panic)
    let mut huge_json_len = vec![0u8; 28];
    huge_json_len[0..4].copy_from_slice(&0x46546C67u32.to_le_bytes());
    huge_json_len[4..8].copy_from_slice(&2u32.to_le_bytes());
    huge_json_len[8..12].copy_from_slice(&28u32.to_le_bytes());
    huge_json_len[12..16].copy_from_slice(&0xFFFF_FFFCu32.to_le_bytes());
    huge_json_len[16..20].copy_from_slice(&0x4E4F534Au32.to_le_bytes());
    assert!(!verify_glb_bytes(&huge_json_len).ok);

    // 2. u16 0xFFFF primitive restart index on a 3-vertex render mesh (previously panicked!)
    let mut bin_restart = Vec::new();
    // 3 positions (36B) + 3 normals (36B) + 3 uv0 (24B) + 3 uv1 (24B) + 3 u16 indices (8B padded)
    for p in [[0.0f32, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]] {
        for v in p {
            bin_restart.extend_from_slice(&v.to_le_bytes());
        }
    }
    for _ in 0..3 {
        for v in [0.0f32, 0.0, 1.0] {
            bin_restart.extend_from_slice(&v.to_le_bytes());
        }
    }
    for uv in [[0.0f32, 0.0], [1.0, 0.0], [0.0, 1.0]] {
        bin_restart.extend_from_slice(&uv[0].to_le_bytes());
        bin_restart.extend_from_slice(&uv[1].to_le_bytes());
    }
    for uv in [[0.1f32, 0.1], [0.9, 0.1], [0.1, 0.9]] {
        bin_restart.extend_from_slice(&uv[0].to_le_bytes());
        bin_restart.extend_from_slice(&uv[1].to_le_bytes());
    }
    bin_restart.extend_from_slice(&0xFFFFu16.to_le_bytes());
    bin_restart.extend_from_slice(&1u16.to_le_bytes());
    bin_restart.extend_from_slice(&2u16.to_le_bytes());
    bin_restart.extend_from_slice(&0u16.to_le_bytes());

    let gltf_restart = serde_json::json!({
        "asset": {"version": "2.0"},
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [{"mesh": 0, "name": "M"}],
        "buffers": [{"byteLength": bin_restart.len()}],
        "bufferViews": [
            {"buffer": 0, "byteOffset": 0, "byteLength": 36},
            {"buffer": 0, "byteOffset": 36, "byteLength": 36},
            {"buffer": 0, "byteOffset": 72, "byteLength": 24},
            {"buffer": 0, "byteOffset": 96, "byteLength": 24},
            {"buffer": 0, "byteOffset": 120, "byteLength": 6}
        ],
        "accessors": [
            {"bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3", "min": [0, 0, 0], "max": [1, 1, 0]},
            {"bufferView": 1, "componentType": 5126, "count": 3, "type": "VEC3"},
            {"bufferView": 2, "componentType": 5126, "count": 3, "type": "VEC2"},
            {"bufferView": 3, "componentType": 5126, "count": 3, "type": "VEC2"},
            {"bufferView": 4, "componentType": 5123, "count": 3, "type": "SCALAR"}
        ],
        "meshes": [{
            "name": "M",
            "primitives": [{
                "attributes": {"POSITION": 0, "NORMAL": 1, "TEXCOORD_0": 2, "TEXCOORD_1": 3},
                "indices": 4
            }]
        }]
    });
    let rep_restart = verify_glb_bytes(&rebuild_glb_bytes(&gltf_restart, &bin_restart));
    assert!(!rep_restart.ok);
    assert!(rep_restart
        .diagnostics
        .iter()
        .any(|d| d.code == "GLB_PRIMITIVE_RESTART"));
    assert!(rep_restart
        .diagnostics
        .iter()
        .any(|d| d.code == "GLB_IDX_OOB"));

    // 3. Negative offsets, huge counts, non-integer attributes, and bin_len = u32::MAX
    let gltf_garbage = serde_json::json!({
        "asset": {"version": "2.0"},
        "scene": -1,
        "scenes": [{"nodes": [-1, 99]}],
        "nodes": [{"mesh": -1, "scale": "bad", "children": ["nope"]}],
        "buffers": [{"byteLength": u64::MAX}],
        "bufferViews": [
            {"buffer": 1, "byteOffset": -4, "byteLength": 0},
            {"buffer": 0, "byteOffset": u64::MAX - 3, "byteLength": 16}
        ],
        "accessors": [
            {"bufferView": 0, "componentType": 5126, "count": u64::MAX, "type": "VEC3", "byteOffset": -8},
            {"bufferView": 1, "componentType": 5123, "count": 1_000_000_000u64, "type": "SCALAR"}
        ],
        "meshes": [{
            "name": "M",
            "primitives": [{
                "attributes": {"POSITION": 0, "NORMAL": -1, "TANGENT": "bad", "TEXCOORD_1": -2, "COLOR_0": {}},
                "indices": 1,
                "material": -1
            }]
        }]
    });
    let mut bad_bin_hdr = rebuild_glb_bytes(&gltf_garbage, &[0u8; 16]);
    let json_len = u32::from_le_bytes(bad_bin_hdr[12..16].try_into().unwrap()) as usize;
    let bin_hdr_off = 20 + json_len;
    bad_bin_hdr[bin_hdr_off..bin_hdr_off + 4].copy_from_slice(&u32::MAX.to_le_bytes());
    let rep_garbage = verify_glb_bytes(&bad_bin_hdr);
    assert!(!rep_garbage.ok);
}
