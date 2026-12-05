//! Zero-dep OpenUSD ASCII (`.usda`) exporter for UE5.4+ Interchange / USD Stage.
//!
//! - Authors `upAxis = "Z"`, `metersPerUnit = 0.01`, `orientation = "rightHanded"`,
//!   `subdivisionScheme = "none"`, and `subsetFamily:materialBind:familyType = "partition"`.
//! - Converts Y-up RH meters in `CompiledAsset` -> Z-up RH centimeters (`(x*100, -z*100, y*100)`).
//! - Flips UV `V` (`1.0 - v`) for OpenUSD's bottom-left origin and writes indexed `faceVarying` primvars.
//! - Emits `UsdPreviewSurface` with `inputs:opacity` (alpha) and `inputs:diffuseColor`.
//! - Places name-independent `purpose = "guide"` `UsdPhysics` colliders (`Collision_XX`) and
//!   `SOCKET_` Xforms outside `variantSet "LOD"`.

use crate::collision::quickhull_3d;
use crate::hygiene::{aabb_f32, canon_f32};
use crate::verify::{verify_hull_geometry, VerifyOptions};
use crate::{
    AssetEmitter, CompiledAsset, CompiledCollider, CompiledLod, CompiledSocket, DiagLevel,
};
use forma_core::math::Vec3;
use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet};
use std::io::Write;

pub struct UsdaEmitter;

impl AssetEmitter for UsdaEmitter {
    fn emit(&self, asset: &CompiledAsset, out: &mut dyn Write) -> Result<(), String> {
        let text = emit_usda_string(asset)?;
        out.write_all(text.as_bytes())
            .map_err(|e| format!("write usda: {e}"))
    }
}

#[inline]
fn round_7(val: f32) -> f32 {
    let v = canon_f32(val);
    let rounded = ((v as f64 * 10_000_000.0).round() / 10_000_000.0) as f32;
    if rounded == 0.0 {
        0.0
    } else {
        rounded
    }
}

#[inline]
fn yup_to_zup_cm(p: [f32; 3]) -> [f32; 3] {
    [
        round_7(p[0] * 100.0),
        round_7(-p[2] * 100.0),
        round_7(p[1] * 100.0),
    ]
}

struct UsdColliderGeometry<'a> {
    points: Vec<[f32; 3]>,
    indices: Cow<'a, [u32]>,
}

/// The USD point type stores centimetres in binary32. An almost coplanar
/// triangle can tilt when its vertices are rounded into that representation.
/// Re-hull the serialized points if their original connectivity is invalid.
fn collider_in_centimetres(col: &CompiledCollider) -> Result<UsdColliderGeometry<'_>, String> {
    let pts: Vec<_> = col.positions.iter().map(|&p| yup_to_zup_cm(p)).collect();
    let opts = VerifyOptions {
        max_hull_verts: usize::MAX,
        ..VerifyOptions::default()
    };
    let valid = |pos: &[[f32; 3]], indices: &[u32], metres_per_unit| {
        let mut diagnostics = Vec::new();
        verify_hull_geometry(
            &col.name,
            pos,
            indices,
            metres_per_unit,
            &opts,
            &mut diagnostics,
        );
        diagnostics.iter().all(|d| d.level != DiagLevel::Error)
    };
    if valid(&pts, &col.indices, 0.01) || !valid(&col.positions, &col.indices, 1.0) {
        return Ok(UsdColliderGeometry {
            points: pts,
            indices: Cow::Borrowed(&col.indices),
        });
    }
    let source: Vec<_> = pts
        .iter()
        .map(|p| Vec3::from_array(p.map(f64::from)))
        .collect();
    let (vertices, triangles) = quickhull_3d(&source).ok_or_else(|| {
        format!(
            "{}: could not rebuild convex hull in USD centimetres",
            col.name
        )
    })?;
    let points: Vec<_> = vertices.into_iter().map(Vec3::to_f32_array).collect();
    let indices: Vec<_> = triangles
        .into_iter()
        .flatten()
        .map(|index| index as u32)
        .collect();
    if !valid(&points, &indices, 0.01) {
        return Err(format!(
            "{}: rebuilt USD hull failed convexity validation",
            col.name
        ));
    }
    Ok(UsdColliderGeometry {
        points,
        indices: Cow::Owned(indices),
    })
}

#[inline]
fn yup_to_zup_dir(n: [f32; 3]) -> [f32; 3] {
    let [x, y, z] = [n[0] as f64, -n[2] as f64, n[1] as f64];
    let len = (x * x + y * y + z * z).sqrt();
    if len > 1e-12 && len.is_finite() {
        [
            canon_f32((x / len) as f32),
            canon_f32((y / len) as f32),
            canon_f32((z / len) as f32),
        ]
    } else {
        [0.0, 0.0, 1.0]
    }
}

#[inline]
fn yup_to_zup_quat_wxyz(q_xyzw: [f32; 4]) -> [f32; 4] {
    // Left-multiply by +90 deg X rotation q_C = (cos45, sin45, 0, 0) so socket local axes
    // (including +Z normal) map via (x, y, z) -> (x, -z, y) into Z-up world space.
    let len = ((q_xyzw[0] as f64).powi(2)
        + (q_xyzw[1] as f64).powi(2)
        + (q_xyzw[2] as f64).powi(2)
        + (q_xyzw[3] as f64).powi(2))
    .sqrt();
    let [x, y, z, w] = if len > 1e-12 && len.is_finite() {
        [
            q_xyzw[0] as f64 / len,
            q_xyzw[1] as f64 / len,
            q_xyzw[2] as f64 / len,
            q_xyzw[3] as f64 / len,
        ]
    } else {
        [0.0, 0.0, 0.0, 1.0]
    };
    let s = std::f64::consts::FRAC_1_SQRT_2;
    [
        canon_f32((s * (w - x)) as f32),
        canon_f32((s * (w + x)) as f32),
        canon_f32((s * (y - z)) as f32),
        canon_f32((s * (y + z)) as f32),
    ]
}

#[inline]
fn push_f32(buf: &mut String, val: f32) {
    let v = canon_f32(val);
    let rounded = (v as f64 * 10_000_000.0).round() / 10_000_000.0;
    if rounded == 0.0 {
        buf.push('0');
        return;
    }
    let s = format!("{rounded:.7}");
    let trimmed = s.trim_end_matches('0').trim_end_matches('.');
    buf.push_str(if trimmed == "-0" { "0" } else { trimmed });
}

fn push_vec3_list(buf: &mut String, pts: &[[f32; 3]]) {
    buf.push('[');
    for (i, p) in pts.iter().enumerate() {
        if i > 0 {
            buf.push_str(", ");
        }
        buf.push('(');
        push_f32(buf, p[0]);
        buf.push_str(", ");
        push_f32(buf, p[1]);
        buf.push_str(", ");
        push_f32(buf, p[2]);
        buf.push(')');
    }
    buf.push(']');
}

fn push_vec2_list(buf: &mut String, uvs: &[[f32; 2]]) {
    buf.push('[');
    for (i, u) in uvs.iter().enumerate() {
        if i > 0 {
            buf.push_str(", ");
        }
        buf.push('(');
        push_f32(buf, u[0]);
        buf.push_str(", ");
        push_f32(buf, u[1]);
        buf.push(')');
    }
    buf.push(']');
}

fn push_int_list(buf: &mut String, ints: &[u32]) {
    buf.push('[');
    for (i, &v) in ints.iter().enumerate() {
        if i > 0 {
            buf.push_str(", ");
        }
        buf.push_str(&v.to_string());
    }
    buf.push(']');
}

fn sanitize_prim_name(s: &str) -> String {
    let clean: String = s
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '_' {
                c
            } else {
                '_'
            }
        })
        .collect();
    let trimmed = clean.trim_matches('_');
    if trimmed.is_empty() {
        "Prim".into()
    } else if trimmed.chars().next().is_some_and(|c| c.is_ascii_digit()) {
        format!("M_{trimmed}")
    } else {
        trimmed.to_string()
    }
}

// ============================================================================
// Tier 2 (Isolatable): displayColor/displayOpacity masks & SOCKET_ Xforms
// ============================================================================

fn emit_tier2_vertex_masks(
    buf: &mut String,
    indent: &str,
    colors_rgb: &[[f32; 3]],
    colors_a: &[f32],
) {
    buf.push_str(&format!("{indent}    color3f[] primvars:displayColor = "));
    push_vec3_list(buf, colors_rgb);
    buf.push_str(" (\n");
    buf.push_str(&format!(
        "{indent}        interpolation = \"faceVarying\"\n{indent}    )\n"
    ));
    emit_mask_channel(buf, indent, "displayOpacity", colors_a.iter().copied());
    for (channel, name) in ["ao", "edgeWear", "height"].into_iter().enumerate() {
        emit_mask_channel(buf, indent, name, colors_rgb.iter().map(|rgb| rgb[channel]));
    }
    emit_mask_channel(buf, indent, "blend", colors_a.iter().copied());
}

fn emit_mask_channel(
    buf: &mut String,
    indent: &str,
    name: &str,
    values: impl Iterator<Item = f32>,
) {
    buf.push_str(&format!("{indent}    float[] primvars:{name} = ["));
    for (i, value) in values.enumerate() {
        if i > 0 {
            buf.push_str(", ");
        }
        push_f32(buf, value);
    }
    buf.push_str("] (\n");
    buf.push_str(&format!(
        "{indent}        interpolation = \"faceVarying\"\n{indent}    )\n"
    ));
}

fn emit_tier2_socket_xforms(
    buf: &mut String,
    sockets: &[CompiledSocket],
    unique_sibling: &mut impl FnMut(&str) -> String,
) {
    for s in sockets {
        let t = yup_to_zup_cm(s.translation);
        let q = yup_to_zup_quat_wxyz(s.rotation_xyzw);
        let sname = unique_sibling(&s.name);
        buf.push_str(&format!("    def Xform \"{sname}\"\n    {{\n"));
        buf.push_str("        double3 xformOp:translate = (");
        push_f32(buf, t[0]);
        buf.push_str(", ");
        push_f32(buf, t[1]);
        buf.push_str(", ");
        push_f32(buf, t[2]);
        buf.push_str(")\n        quatf xformOp:orient = (");
        push_f32(buf, q[0]);
        buf.push_str(", ");
        push_f32(buf, q[1]);
        buf.push_str(", ");
        push_f32(buf, q[2]);
        buf.push_str(", ");
        push_f32(buf, q[3]);
        buf.push_str(")\n        uniform token[] xformOpOrder = [\"xformOp:translate\", \"xformOp:orient\"]\n    }\n\n");
    }
}

// ============================================================================
// Tier 1: Core OpenUSD Render Mesh, Materials, GeomSubsets & Physics Colliders
// ============================================================================

fn emit_lod_mesh(
    buf: &mut String,
    indent: &str,
    prim_name: &str,
    asset: &CompiledAsset,
    lod: &CompiledLod,
    mat_prims: &[String],
) {
    let mut points: Vec<[f32; 3]> = Vec::new();
    let mut face_counts: Vec<u32> = Vec::new();
    let mut face_indices: Vec<u32> = Vec::new();
    let mut normals_fv: Vec<[f32; 3]> = Vec::new();
    let mut uv0_pool: Vec<[f32; 2]> = Vec::new();
    let mut uv0_indices: Vec<u32> = Vec::new();
    let mut uv0_map: BTreeMap<[i64; 2], u32> = BTreeMap::new();
    let mut has_uv1 = false;
    let mut uv1_pool: Vec<[f32; 2]> = Vec::new();
    let mut uv1_indices: Vec<u32> = Vec::new();
    let mut uv1_map: BTreeMap<[i64; 2], u32> = BTreeMap::new();
    let mut has_colors = false;
    let mut colors_rgb: Vec<[f32; 3]> = Vec::new();
    let mut colors_a: Vec<f32> = Vec::new();
    let mut subsets: Vec<(u16, Vec<u32>)> = Vec::new();

    for prim in &lod.primitives {
        let base_v = points.len() as u32;
        for &p in &prim.positions {
            points.push(yup_to_zup_cm(p));
        }
        let mut mat_faces = Vec::with_capacity(prim.indices.len() / 3);
        for tri in prim.indices.chunks_exact(3) {
            let fi = face_counts.len() as u32;
            face_counts.push(3);
            mat_faces.push(fi);
            for &vi_local in tri {
                let vi = vi_local as usize;
                face_indices.push(base_v + vi_local);
                normals_fv.push(yup_to_zup_dir(prim.normals[vi]));

                let [u, v] = prim.uv0[vi];
                let fv = round_7(1.0 - v);
                let u_canon = round_7(u);
                let uk = [
                    (u_canon as f64 * 1e7).round() as i64,
                    (fv as f64 * 1e7).round() as i64,
                ];
                let ui = *uv0_map.entry(uk).or_insert_with(|| {
                    let idx = uv0_pool.len() as u32;
                    uv0_pool.push([u_canon, fv]);
                    idx
                });
                uv0_indices.push(ui);

                if let Some(ref u1s) = prim.uv1 {
                    has_uv1 = true;
                    let [u1, v1] = u1s[vi];
                    let fv1 = round_7(1.0 - v1);
                    let u1c = round_7(u1);
                    let uk1 = [
                        (u1c as f64 * 1e7).round() as i64,
                        (fv1 as f64 * 1e7).round() as i64,
                    ];
                    let ui1 = *uv1_map.entry(uk1).or_insert_with(|| {
                        let idx = uv1_pool.len() as u32;
                        uv1_pool.push([u1c, fv1]);
                        idx
                    });
                    uv1_indices.push(ui1);
                }

                if let Some(ref cols) = prim.colors {
                    has_colors = true;
                    let c = cols[vi];
                    colors_rgb.push([
                        c[0] as f32 / 255.0,
                        c[1] as f32 / 255.0,
                        c[2] as f32 / 255.0,
                    ]);
                    colors_a.push(c[3] as f32 / 255.0);
                }
            }
        }
        if !mat_faces.is_empty() {
            subsets.push((prim.mat_id, mat_faces));
        }
    }

    let (bmin, bmax) = aabb_f32(&points);
    let root_name = sanitize_prim_name(&asset.name);
    buf.push_str(&format!("{indent}def Mesh \"{prim_name}\" (\n"));
    let collision_schema = if asset.colliders.is_empty() {
        ""
    } else {
        ", \"PhysicsCollisionAPI\""
    };
    buf.push_str(&format!(
        "{indent}    prepend apiSchemas = [\"MaterialBindingAPI\"{collision_schema}]\n"
    ));
    buf.push_str(&format!("{indent})\n{indent}{{\n"));
    if !asset.colliders.is_empty() {
        // Unreal's USD Stage importer enables sibling guide collision through the render mesh.
        buf.push_str(&format!(
            "{indent}    bool physics:collisionEnabled = true\n"
        ));
    }
    buf.push_str(&format!(
        "{indent}    uniform token subdivisionScheme = \"none\"\n"
    ));
    buf.push_str(&format!(
        "{indent}    uniform token orientation = \"rightHanded\"\n"
    ));
    if !subsets.is_empty() {
        buf.push_str(&format!(
            "{indent}    uniform token subsetFamily:materialBind:familyType = \"partition\"\n"
        ));
    }
    if lod
        .primitives
        .iter()
        .any(|prim| asset.materials[usize::from(prim.mat_id)].double_sided)
    {
        buf.push_str(&format!("{indent}    uniform bool doubleSided = true\n"));
    }
    buf.push_str(&format!("{indent}    float3[] extent = "));
    push_vec3_list(buf, &[bmin, bmax]);
    buf.push('\n');
    buf.push_str(&format!("{indent}    int[] faceVertexCounts = "));
    push_int_list(buf, &face_counts);
    buf.push('\n');
    buf.push_str(&format!("{indent}    int[] faceVertexIndices = "));
    push_int_list(buf, &face_indices);
    buf.push('\n');
    buf.push_str(&format!("{indent}    point3f[] points = "));
    push_vec3_list(buf, &points);
    buf.push('\n');
    buf.push_str(&format!("{indent}    normal3f[] normals = "));
    push_vec3_list(buf, &normals_fv);
    buf.push_str(" (\n");
    buf.push_str(&format!(
        "{indent}        interpolation = \"faceVarying\"\n{indent}    )\n"
    ));

    buf.push_str(&format!("{indent}    texCoord2f[] primvars:st = "));
    push_vec2_list(buf, &uv0_pool);
    buf.push_str(" (\n");
    buf.push_str(&format!(
        "{indent}        interpolation = \"faceVarying\"\n{indent}    )\n"
    ));
    buf.push_str(&format!("{indent}    int[] primvars:st:indices = "));
    push_int_list(buf, &uv0_indices);
    buf.push('\n');

    if has_uv1 {
        buf.push_str(&format!("{indent}    texCoord2f[] primvars:st1 = "));
        push_vec2_list(buf, &uv1_pool);
        buf.push_str(" (\n");
        buf.push_str(&format!(
            "{indent}        interpolation = \"faceVarying\"\n{indent}    )\n"
        ));
        buf.push_str(&format!("{indent}    int[] primvars:st1:indices = "));
        push_int_list(buf, &uv1_indices);
        buf.push('\n');
    }

    if has_colors {
        emit_tier2_vertex_masks(buf, indent, &colors_rgb, &colors_a);
    }

    for (mat_id, faces) in subsets {
        let mid = mat_id as usize;
        let mname = &mat_prims[mid];
        buf.push_str(&format!(
            "{indent}    def GeomSubset \"mat_{mid:02}_{mname}\" (\n{indent}        prepend apiSchemas = [\"MaterialBindingAPI\"]\n{indent}    )\n{indent}    {{\n"
        ));
        buf.push_str(&format!(
            "{indent}        uniform token elementType = \"face\"\n"
        ));
        buf.push_str(&format!(
            "{indent}        uniform token familyName = \"materialBind\"\n"
        ));
        buf.push_str(&format!("{indent}        int[] indices = "));
        push_int_list(buf, &faces);
        buf.push('\n');
        buf.push_str(&format!(
            "{indent}        rel material:binding = </{root_name}/Materials/{mname}>\n"
        ));
        buf.push_str(&format!("{indent}    }}\n"));
    }

    buf.push_str(&format!("{indent}}}\n"));
}

fn check_finite<const N: usize>(data: &[[f32; N]], label: &str) -> Result<(), String> {
    for (i, v) in data.iter().enumerate() {
        if v.iter().any(|x| !x.is_finite()) {
            return Err(format!("{label} has non-finite value at index {i}"));
        }
    }
    Ok(())
}

fn validate_usda_asset(asset: &CompiledAsset) -> Result<(), String> {
    if asset.lods.is_empty() {
        return Err("CompiledAsset has no LODs".into());
    }
    if asset.materials.is_empty() {
        return Err("CompiledAsset has no materials".into());
    }
    for (mi, m) in asset.materials.iter().enumerate() {
        if !m.is_finite() {
            return Err(format!(
                "USDA material {mi} ({}) has non-finite parameter",
                m.name
            ));
        }
    }
    for (si, s) in asset.sockets.iter().enumerate() {
        if s.translation.iter().any(|v| !v.is_finite())
            || s.rotation_xyzw.iter().any(|v| !v.is_finite())
        {
            return Err(format!(
                "USDA socket {si} ({}) has non-finite transform",
                s.name
            ));
        }
    }
    for (ci, col) in asset.colliders.iter().enumerate() {
        if col.positions.is_empty() || col.indices.is_empty() {
            return Err(format!("USDA collider {ci} ({}) is empty", col.name));
        }
        if col.indices.len() % 3 != 0 {
            return Err(format!(
                "USDA collider {ci} ({}) indices not multiple of 3",
                col.name
            ));
        }
        if col
            .indices
            .iter()
            .any(|&ix| (ix as usize) >= col.positions.len())
        {
            return Err(format!(
                "USDA collider {ci} ({}) has out-of-bounds index",
                col.name
            ));
        }
        check_finite(
            &col.positions,
            &format!("USDA collider {ci} ({})", col.name),
        )?;
    }
    for lod in &asset.lods {
        if lod.primitives.is_empty() {
            return Err(format!("USDA LOD{} has no primitives", lod.level));
        }
        let expect_uv1 = lod.primitives[0].uv1.is_some();
        let expect_col = lod.primitives[0].colors.is_some();
        let mut seen_mats = BTreeSet::new();
        for (pi, p) in lod.primitives.iter().enumerate() {
            if (p.mat_id as usize) >= asset.materials.len() {
                return Err(format!(
                    "USDA LOD{} primitive {pi} references out-of-bounds material {} >= {}",
                    lod.level,
                    p.mat_id,
                    asset.materials.len()
                ));
            }
            if !seen_mats.insert(p.mat_id) {
                return Err(format!(
                    "USDA LOD{} has duplicate mat_id {}",
                    lod.level, p.mat_id
                ));
            }
            if p.positions.is_empty() || p.indices.is_empty() {
                return Err(format!("USDA LOD{} primitive {pi} is empty", lod.level));
            }
            if p.indices.len() % 3 != 0 {
                return Err(format!(
                    "USDA LOD{} primitive {pi} indices not multiple of 3",
                    lod.level
                ));
            }
            let nv = p.positions.len();
            if p.normals.len() != nv || p.uv0.len() != nv {
                return Err(format!(
                    "USDA LOD{} primitive {pi} attribute length mismatch",
                    lod.level
                ));
            }
            if p.uv1.is_some() != expect_uv1 || p.colors.is_some() != expect_col {
                return Err(format!(
                    "USDA LOD{} primitive {pi} has inconsistent uv1/colors presence",
                    lod.level
                ));
            }
            if p.uv1.as_ref().is_some_and(|u| u.len() != nv)
                || p.colors.as_ref().is_some_and(|c| c.len() != nv)
            {
                return Err(format!(
                    "USDA LOD{} primitive {pi} optional attribute length mismatch",
                    lod.level
                ));
            }
            if p.indices.iter().any(|&ix| (ix as usize) >= nv) {
                return Err(format!(
                    "USDA LOD{} primitive {pi} has out-of-bounds index",
                    lod.level
                ));
            }
            check_finite(
                &p.positions,
                &format!("USDA LOD{} primitive {pi} positions", lod.level),
            )?;
            check_finite(
                &p.normals,
                &format!("USDA LOD{} primitive {pi} normals", lod.level),
            )?;
            check_finite(&p.uv0, &format!("USDA LOD{} primitive {pi} uv0", lod.level))?;
            if let Some(ref u1) = p.uv1 {
                check_finite(u1, &format!("USDA LOD{} primitive {pi} uv1", lod.level))?;
            }
        }
    }
    Ok(())
}

pub fn emit_usda_string(asset: &CompiledAsset) -> Result<String, String> {
    validate_usda_asset(asset)?;
    let root_name = sanitize_prim_name(&asset.name);
    let mut buf = String::with_capacity(64 * 1024);
    let has_multi_lod = asset.lods.len() > 1;

    buf.push_str("#usda 1.0\n(\n");
    buf.push_str(&format!("    defaultPrim = \"{root_name}\"\n"));
    buf.push_str("    metersPerUnit = 0.01\n");
    buf.push_str("    upAxis = \"Z\"\n");
    buf.push_str("    doc = \"Exported by forma-ue\"\n)\n\n");

    if has_multi_lod {
        buf.push_str(&format!(
            "def Xform \"{root_name}\" (\n    kind = \"component\"\n    variants = {{\n        string LOD = \"LOD0\"\n    }}\n    prepend variantSets = \"LOD\"\n)\n{{\n"
        ));
    } else {
        buf.push_str(&format!(
            "def Xform \"{root_name}\" (\n    kind = \"component\"\n)\n{{\n"
        ));
    }

    // Shared materials scope outside VariantSet
    buf.push_str("    def Scope \"Materials\"\n    {\n");
    let mut mat_prims: Vec<String> = Vec::with_capacity(asset.materials.len());
    for (i, m) in asset.materials.iter().enumerate() {
        let mname = format!("{}_{i:02}", sanitize_prim_name(&m.name));
        let r = m.color[0].clamp(0.0, 1.0);
        let g = m.color[1].clamp(0.0, 1.0);
        let b = m.color[2].clamp(0.0, 1.0);
        let alpha = m.color[3].clamp(0.0, 1.0);
        let transmission = m.transmission.clamp(0.0, 1.0);
        let opacity = alpha * (1.0 - transmission);
        let metallic = m.metallic.clamp(0.0, 1.0);
        let roughness = m.roughness.clamp(0.0, 1.0);
        buf.push_str(&format!(
            "        def Material \"{mname}\"\n        {{\n            token outputs:surface.connect = </{root_name}/Materials/{mname}/PBRShader.outputs:surface>\n            def Shader \"PBRShader\"\n            {{\n                uniform token info:id = \"UsdPreviewSurface\"\n                color3f inputs:diffuseColor = ("
        ));
        push_f32(&mut buf, r);
        buf.push_str(", ");
        push_f32(&mut buf, g);
        buf.push_str(", ");
        push_f32(&mut buf, b);
        buf.push_str(")\n                float inputs:metallic = ");
        push_f32(&mut buf, metallic);
        buf.push_str("\n                float inputs:roughness = ");
        push_f32(&mut buf, roughness);
        buf.push_str("\n                float inputs:opacity = ");
        push_f32(&mut buf, opacity);
        let ior = m.ior.clamp(1.0, 3.0);
        if ior != 1.5 {
            buf.push_str("\n                float inputs:ior = ");
            push_f32(&mut buf, ior);
        }
        let emissive = m
            .emissive
            .map(|v| v.clamp(0.0, 1.0) * m.emissive_strength.max(0.0));
        if emissive.iter().any(|&v| v > 0.0) {
            buf.push_str("\n                color3f inputs:emissiveColor = (");
            push_f32(&mut buf, emissive[0]);
            buf.push_str(", ");
            push_f32(&mut buf, emissive[1]);
            buf.push_str(", ");
            push_f32(&mut buf, emissive[2]);
            buf.push(')');
        }
        buf.push_str("\n                token outputs:surface\n            }\n");
        if transmission > 0.0 {
            // UsdPreviewSurface can approximate optical transmission via opacity.
            // Retain the inputs for consumers that can reconstruct the original material.
            buf.push_str("            custom float forma:transmission = ");
            push_f32(&mut buf, transmission);
            buf.push_str("\n            custom float forma:alpha = ");
            push_f32(&mut buf, alpha);
            buf.push('\n');
        }
        if m.double_sided {
            buf.push_str("            custom bool forma:doubleSided = true\n");
        }
        buf.push_str("        }\n");
        mat_prims.push(mname);
    }
    buf.push_str("    }\n\n");

    let mut used_siblings: BTreeSet<String> = BTreeSet::new();
    used_siblings.insert("Materials".into());
    let mut unique_sibling = |raw: &str| -> String {
        let base = sanitize_prim_name(raw);
        if used_siblings.insert(base.clone()) {
            return base;
        }
        let mut idx = 1usize;
        loop {
            let cand = format!("{base}_{idx:02}");
            if used_siblings.insert(cand.clone()) {
                return cand;
            }
            idx += 1;
        }
    };
    let single_lod_mesh_name = if !has_multi_lod {
        Some(unique_sibling(&root_name))
    } else {
        None
    };

    // Semantic sockets outside VariantSet (Tier 2)
    emit_tier2_socket_xforms(&mut buf, &asset.sockets, &mut unique_sibling);

    // Name-independent OpenUSD Physics collision prims outside VariantSet
    for (ci, col) in asset.colliders.iter().enumerate() {
        let cname = unique_sibling(&format!("Collision_{ci:02}"));
        let UsdColliderGeometry {
            points: pts_cm,
            indices,
        } = collider_in_centimetres(col)?;
        let (bmin, bmax) = aabb_f32(&pts_cm);
        let fc: Vec<u32> = vec![3; indices.len() / 3];

        buf.push_str(&format!(
            "    def Mesh \"{cname}\" (\n        prepend apiSchemas = [\"PhysicsCollisionAPI\", \"PhysicsMeshCollisionAPI\"]\n    )\n    {{\n"
        ));
        buf.push_str("        uniform token purpose = \"guide\"\n");
        buf.push_str("        uniform token subdivisionScheme = \"none\"\n");
        buf.push_str("        uniform token orientation = \"rightHanded\"\n");
        buf.push_str("        uniform token physics:approximation = \"none\"\n");
        buf.push_str("        bool physics:collisionEnabled = true\n");
        buf.push_str("        float3[] extent = ");
        push_vec3_list(&mut buf, &[bmin, bmax]);
        buf.push('\n');
        buf.push_str("        int[] faceVertexCounts = ");
        push_int_list(&mut buf, &fc);
        buf.push('\n');
        buf.push_str("        int[] faceVertexIndices = ");
        push_int_list(&mut buf, &indices);
        buf.push('\n');
        buf.push_str("        point3f[] points = ");
        push_vec3_list(&mut buf, &pts_cm);
        buf.push_str("\n    }\n\n");
    }

    if has_multi_lod {
        buf.push_str("    variantSet \"LOD\" = {\n");
        for lod in &asset.lods {
            let lod_key = format!("LOD{}", lod.level);
            buf.push_str(&format!("        \"{lod_key}\" {{\n"));
            emit_lod_mesh(&mut buf, "            ", &lod_key, asset, lod, &mat_prims);
            buf.push_str("        }\n");
        }
        buf.push_str("    }\n");
    } else {
        let mesh_name = single_lod_mesh_name.as_deref().unwrap_or(&root_name);
        emit_lod_mesh(
            &mut buf,
            "    ",
            mesh_name,
            asset,
            &asset.lods[0],
            &mat_prims,
        );
    }

    buf.push_str("}\n");
    Ok(buf)
}
