//! Exact GLB 2.0 binary writer for UE5.4+ Interchange.
//!
//! - Keeps coordinates in meters, Y-up RH (glTF 2.0 mandated units; UE5 Interchange converts m -> cm).
//! - Uses split, tightly-packed per-attribute bufferViews (4-byte aligned inside BIN).
//! - Enforces glTF 2.0 §3.7.2.1 `u16` max-vertex rule (`positions.len() <= 65535`, max index `65534`).
//! - Emits canonical LOD0 materials (with `alphaMode: "BLEND"` when alpha < 1.0) in every LOD GLB
//!   and places `UBX_`/`UCX_` colliders as sibling nodes.

use crate::hygiene::{aabb_f32, canon_f32};
use crate::{AssetEmitter, CompiledAsset, CompiledSocket};
use serde_json::json;
use std::collections::BTreeSet;
use std::io::Write;

pub struct GlbEmitter {
    pub lod_level: u8,
    pub include_colliders: bool,
    pub include_sockets: bool,
}

impl Default for GlbEmitter {
    fn default() -> Self {
        Self {
            lod_level: 0,
            include_colliders: true,
            include_sockets: true,
        }
    }
}

impl AssetEmitter for GlbEmitter {
    fn emit(&self, asset: &CompiledAsset, out: &mut dyn Write) -> Result<(), String> {
        let bytes = emit_glb_bytes(
            asset,
            self.lod_level,
            self.include_colliders,
            self.include_sockets,
        )?;
        out.write_all(&bytes).map_err(|e| format!("write glb: {e}"))
    }
}

fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 4);
    for ch in s.chars() {
        match ch {
            '\\' => out.push_str("\\\\"),
            '"' => out.push_str("\\\""),
            '\x08' => out.push_str("\\b"),
            '\x0c' => out.push_str("\\f"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                use std::fmt::Write;
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out
}

#[inline]
fn pad4_bin(bin: &mut Vec<u8>) {
    while (bin.len() & 3) != 0 {
        bin.push(0);
    }
}

fn check_finite_slice<const N: usize>(data: &[[f32; N]], label: &str) -> Result<(), String> {
    for (i, v) in data.iter().enumerate() {
        if v.iter().any(|x| !x.is_finite()) {
            return Err(format!("{label} has non-finite value at index {i}"));
        }
    }
    Ok(())
}

fn pos_bounds(positions: &[[f32; 3]]) -> ([f32; 3], [f32; 3]) {
    aabb_f32(positions)
}

fn append_f32x3(bin: &mut Vec<u8>, data: &[[f32; 3]]) -> (usize, usize) {
    pad4_bin(bin);
    let off = bin.len();
    for v in data {
        bin.extend_from_slice(&canon_f32(v[0]).to_le_bytes());
        bin.extend_from_slice(&canon_f32(v[1]).to_le_bytes());
        bin.extend_from_slice(&canon_f32(v[2]).to_le_bytes());
    }
    (off, data.len() * 12)
}

fn append_f32x4(bin: &mut Vec<u8>, data: &[[f32; 4]]) -> (usize, usize) {
    pad4_bin(bin);
    let off = bin.len();
    for v in data {
        bin.extend_from_slice(&canon_f32(v[0]).to_le_bytes());
        bin.extend_from_slice(&canon_f32(v[1]).to_le_bytes());
        bin.extend_from_slice(&canon_f32(v[2]).to_le_bytes());
        bin.extend_from_slice(&canon_f32(v[3]).to_le_bytes());
    }
    (off, data.len() * 16)
}

fn append_f32x2(bin: &mut Vec<u8>, data: &[[f32; 2]]) -> (usize, usize) {
    pad4_bin(bin);
    let off = bin.len();
    for v in data {
        bin.extend_from_slice(&canon_f32(v[0]).to_le_bytes());
        bin.extend_from_slice(&canon_f32(v[1]).to_le_bytes());
    }
    (off, data.len() * 8)
}

fn append_u8x4(bin: &mut Vec<u8>, data: &[[u8; 4]]) -> (usize, usize) {
    pad4_bin(bin);
    let off = bin.len();
    for v in data {
        bin.extend_from_slice(v);
    }
    (off, data.len() * 4)
}

fn append_indices(bin: &mut Vec<u8>, vert_count: usize, indices: &[u32]) -> (usize, usize, u32) {
    pad4_bin(bin);
    let off = bin.len();
    // glTF 2.0 §3.7.2.1: 0xFFFF is reserved primitive-restart, so max u16 index is 65534 (<= 65535 verts)
    let use_u16 = vert_count <= 65535 && indices.iter().all(|&i| i < 65535);
    let (ctype, blen) = if use_u16 {
        for &ix in indices {
            bin.extend_from_slice(&(ix as u16).to_le_bytes());
        }
        (5123u32, indices.len() * 2)
    } else {
        for &ix in indices {
            bin.extend_from_slice(&ix.to_le_bytes());
        }
        (5125u32, indices.len() * 4)
    };
    pad4_bin(bin);
    (off, blen, ctype)
}

// ============================================================================
// Tier 2 (Isolatable): Linear COLOR_0 vertex masks & Semantic SOCKET_ nodes
// ============================================================================

fn append_tier2_color_mask_attr(
    cols: &[[u8; 4]],
    bin: &mut Vec<u8>,
    push_bv: &mut impl FnMut(usize, usize, u32) -> usize,
    accs: &mut Vec<String>,
    attrs: &mut String,
) {
    let (c_off, c_len) = append_u8x4(bin, cols);
    let c_bv = push_bv(c_off, c_len, 34962);
    let c_acc = accs.len();
    accs.push(format!(
        r#"{{"bufferView":{c_bv},"componentType":5121,"normalized":true,"count":{},"type":"VEC4"}}"#,
        cols.len()
    ));
    attrs.push_str(&format!(r#","COLOR_0":{c_acc}"#));
}

fn normalize_socket_quat(q: [f32; 4]) -> [f32; 4] {
    let len = ((q[0] as f64).powi(2)
        + (q[1] as f64).powi(2)
        + (q[2] as f64).powi(2)
        + (q[3] as f64).powi(2))
    .sqrt();
    if len <= 1e-12 || !len.is_finite() {
        return [0.0, 0.0, 0.0, 1.0];
    }
    [
        canon_f32((q[0] as f64 / len) as f32),
        canon_f32((q[1] as f64 / len) as f32),
        canon_f32((q[2] as f64 / len) as f32),
        canon_f32((q[3] as f64 / len) as f32),
    ]
}

fn build_tier2_socket_nodes(
    sockets: &[CompiledSocket],
    base_node_idx: usize,
) -> Result<(Vec<String>, Vec<usize>), String> {
    let mut socket_nodes = Vec::with_capacity(sockets.len());
    let mut child_indices = Vec::with_capacity(sockets.len());
    for (si, s) in sockets.iter().enumerate() {
        if s.translation.iter().any(|v| !v.is_finite())
            || s.rotation_xyzw.iter().any(|v| !v.is_finite())
        {
            return Err(format!(
                "GLB socket {si} ({}) has non-finite transform",
                s.name
            ));
        }
        let rot = normalize_socket_quat(s.rotation_xyzw);
        child_indices.push(base_node_idx + socket_nodes.len());
        socket_nodes.push(format!(
            r#"{{"name":"{}","translation":[{},{},{}],"rotation":[{},{},{},{}]}}"#,
            json_escape(&s.name),
            canon_f32(s.translation[0]),
            canon_f32(s.translation[1]),
            canon_f32(s.translation[2]),
            rot[0],
            rot[1],
            rot[2],
            rot[3],
        ));
    }
    Ok((socket_nodes, child_indices))
}

// ============================================================================
// Tier 1: Core GLB 2.0 Scene, Materials, Geometry & Sibling Colliders
// ============================================================================

pub fn emit_glb_bytes(
    asset: &CompiledAsset,
    lod_level: u8,
    include_colliders: bool,
    include_sockets: bool,
) -> Result<Vec<u8>, String> {
    if asset.materials.is_empty() {
        return Err("CompiledAsset has no materials".into());
    }
    for (mi, m) in asset.materials.iter().enumerate() {
        if !m.is_finite() {
            return Err(format!(
                "GLB material {mi} ({}) has non-finite parameter",
                m.name
            ));
        }
    }
    let lod = asset
        .lods
        .iter()
        .find(|l| l.level == lod_level)
        .ok_or_else(|| format!("CompiledAsset has no LOD{lod_level}"))?;
    if lod.primitives.is_empty() {
        return Err("CompiledAsset LOD has no primitives".into());
    }
    let expect_tan = lod.primitives[0].tangents.is_some();
    let expect_uv1 = lod.primitives[0].uv1.is_some();
    let expect_col = lod.primitives[0].colors.is_some();
    for (pi, p) in lod.primitives.iter().enumerate() {
        if (p.mat_id as usize) >= asset.materials.len() {
            return Err(format!(
                "GLB primitive {pi} references out-of-bounds material {} >= {}",
                p.mat_id,
                asset.materials.len()
            ));
        }
        if p.tangents.is_some() != expect_tan
            || p.uv1.is_some() != expect_uv1
            || p.colors.is_some() != expect_col
        {
            return Err(format!(
                "GLB primitive {pi} has inconsistent optional attribute presence in LOD{lod_level}"
            ));
        }
    }

    let mut bin: Vec<u8> = Vec::with_capacity(4096);
    let mut bviews: Vec<String> = Vec::new();
    let mut accs: Vec<String> = Vec::new();

    let mut push_bv = |off: usize, blen: usize, target: u32| -> usize {
        let idx = bviews.len();
        bviews.push(format!(
            r#"{{"buffer":0,"byteOffset":{off},"byteLength":{blen},"target":{target}}}"#
        ));
        idx
    };

    // Pack render primitives
    let mut prim_jsons: Vec<String> = Vec::with_capacity(lod.primitives.len());
    for (pi, p) in lod.primitives.iter().enumerate() {
        if p.positions.is_empty() || p.indices.is_empty() {
            return Err(format!("GLB primitive {pi} is empty"));
        }
        if p.normals.len() != p.positions.len() || p.uv0.len() != p.positions.len() {
            return Err(format!("GLB primitive {pi} attribute length mismatch"));
        }
        if p.tangents
            .as_ref()
            .is_some_and(|t| t.len() != p.positions.len())
            || p.uv1.as_ref().is_some_and(|u| u.len() != p.positions.len())
            || p.colors
                .as_ref()
                .is_some_and(|c| c.len() != p.positions.len())
        {
            return Err(format!(
                "GLB primitive {pi} optional attribute length mismatch"
            ));
        }
        if p.indices.len() % 3 != 0 {
            return Err(format!("GLB primitive {pi} indices not multiple of 3"));
        }
        if p.indices
            .iter()
            .any(|&ix| (ix as usize) >= p.positions.len())
        {
            return Err(format!("GLB primitive {pi} index out of bounds"));
        }
        check_finite_slice(&p.positions, &format!("GLB primitive {pi} POSITION"))?;
        check_finite_slice(&p.normals, &format!("GLB primitive {pi} NORMAL"))?;
        check_finite_slice(&p.uv0, &format!("GLB primitive {pi} TEXCOORD_0"))?;
        if let Some(ref tans) = p.tangents {
            check_finite_slice(tans, &format!("GLB primitive {pi} TANGENT"))?;
        }
        if let Some(ref u1) = p.uv1 {
            check_finite_slice(u1, &format!("GLB primitive {pi} TEXCOORD_1"))?;
        }

        let (pmin, pmax) = pos_bounds(&p.positions);
        let (pos_off, pos_len) = append_f32x3(&mut bin, &p.positions);
        let pos_bv = push_bv(pos_off, pos_len, 34962);
        let pos_acc = accs.len();
        accs.push(format!(
            r#"{{"bufferView":{pos_bv},"componentType":5126,"count":{},"type":"VEC3","min":[{},{},{}],"max":[{},{},{}]}}"#,
            p.positions.len(), pmin[0], pmin[1], pmin[2], pmax[0], pmax[1], pmax[2]
        ));

        let (nrm_off, nrm_len) = append_f32x3(&mut bin, &p.normals);
        let nrm_bv = push_bv(nrm_off, nrm_len, 34962);
        let nrm_acc = accs.len();
        accs.push(format!(
            r#"{{"bufferView":{nrm_bv},"componentType":5126,"count":{},"type":"VEC3"}}"#,
            p.normals.len()
        ));

        let mut attrs = format!(r#""POSITION":{pos_acc},"NORMAL":{nrm_acc}"#);

        if let Some(ref tans) = p.tangents {
            let (t_off, t_len) = append_f32x4(&mut bin, tans);
            let t_bv = push_bv(t_off, t_len, 34962);
            let t_acc = accs.len();
            accs.push(format!(
                r#"{{"bufferView":{t_bv},"componentType":5126,"count":{},"type":"VEC4"}}"#,
                tans.len()
            ));
            attrs.push_str(&format!(r#","TANGENT":{t_acc}"#));
        }

        let (uv0_off, uv0_len) = append_f32x2(&mut bin, &p.uv0);
        let uv0_bv = push_bv(uv0_off, uv0_len, 34962);
        let uv0_acc = accs.len();
        accs.push(format!(
            r#"{{"bufferView":{uv0_bv},"componentType":5126,"count":{},"type":"VEC2"}}"#,
            p.uv0.len()
        ));
        attrs.push_str(&format!(r#","TEXCOORD_0":{uv0_acc}"#));

        if let Some(ref u1) = p.uv1 {
            let (u1_off, u1_len) = append_f32x2(&mut bin, u1);
            let u1_bv = push_bv(u1_off, u1_len, 34962);
            let u1_acc = accs.len();
            accs.push(format!(
                r#"{{"bufferView":{u1_bv},"componentType":5126,"count":{},"type":"VEC2"}}"#,
                u1.len()
            ));
            attrs.push_str(&format!(r#","TEXCOORD_1":{u1_acc}"#));
        }

        if let Some(ref cols) = p.colors {
            append_tier2_color_mask_attr(cols, &mut bin, &mut push_bv, &mut accs, &mut attrs);
        }

        let (idx_off, idx_len, idx_ctype) = append_indices(&mut bin, p.positions.len(), &p.indices);
        let idx_bv = push_bv(idx_off, idx_len, 34963);
        let idx_acc = accs.len();
        accs.push(format!(
            r#"{{"bufferView":{idx_bv},"componentType":{idx_ctype},"count":{},"type":"SCALAR"}}"#,
            p.indices.len()
        ));

        let mat_idx = p.mat_id as usize;
        prim_jsons.push(format!(
            r#"{{"attributes":{{{attrs}}},"indices":{idx_acc},"material":{mat_idx},"mode":4}}"#
        ));
    }

    let mut meshes_json: Vec<String> = vec![format!(
        r#"{{"name":"{}","primitives":[{}]}}"#,
        json_escape(&asset.name),
        prim_jsons.join(",")
    )];

    // Socket child nodes attached under root mesh node (Tier 2)
    let (socket_nodes, root_children) = if include_sockets {
        build_tier2_socket_nodes(&asset.sockets, 1)?
    } else {
        (Vec::new(), Vec::new())
    };

    let root_node = if root_children.is_empty() {
        format!(r#"{{"mesh":0,"name":"{}"}}"#, json_escape(&asset.name))
    } else {
        let ch: Vec<String> = root_children.iter().map(|i| i.to_string()).collect();
        format!(
            r#"{{"mesh":0,"name":"{}","children":[{}]}}"#,
            json_escape(&asset.name),
            ch.join(",")
        )
    };

    let mut nodes_json: Vec<String> =
        Vec::with_capacity(1 + socket_nodes.len() + asset.colliders.len());
    nodes_json.push(root_node);
    nodes_json.extend(socket_nodes);

    let mut scene_nodes: Vec<String> = vec!["0".into()];

    // Sibling UCX_/UBX_ collider nodes (POSITION + INDICES only, no materials)
    if include_colliders {
        for (ci, col) in asset.colliders.iter().enumerate() {
            if col.positions.is_empty() || col.indices.is_empty() {
                return Err(format!("GLB collider {ci} ({}) is empty", col.name));
            }
            if col.indices.len() % 3 != 0 {
                return Err(format!(
                    "GLB collider {ci} ({}) indices not multiple of 3",
                    col.name
                ));
            }
            if col
                .indices
                .iter()
                .any(|&ix| (ix as usize) >= col.positions.len())
            {
                return Err(format!(
                    "GLB collider {ci} ({}) has out-of-bounds index",
                    col.name
                ));
            }
            check_finite_slice(&col.positions, &format!("GLB collider {ci} ({})", col.name))?;
            let (cmin, cmax) = pos_bounds(&col.positions);
            let (pos_off, pos_len) = append_f32x3(&mut bin, &col.positions);
            let pos_bv = push_bv(pos_off, pos_len, 34962);
            let pos_acc = accs.len();
            accs.push(format!(
                r#"{{"bufferView":{pos_bv},"componentType":5126,"count":{},"type":"VEC3","min":[{},{},{}],"max":[{},{},{}]}}"#,
                col.positions.len(), cmin[0], cmin[1], cmin[2], cmax[0], cmax[1], cmax[2]
            ));

            let (idx_off, idx_len, idx_ctype) =
                append_indices(&mut bin, col.positions.len(), &col.indices);
            let idx_bv = push_bv(idx_off, idx_len, 34963);
            let idx_acc = accs.len();
            accs.push(format!(
                r#"{{"bufferView":{idx_bv},"componentType":{idx_ctype},"count":{},"type":"SCALAR"}}"#,
                col.indices.len()
            ));

            let mesh_idx = meshes_json.len();
            meshes_json.push(format!(
                r#"{{"name":"{}","primitives":[{{"attributes":{{"POSITION":{pos_acc}}},"indices":{idx_acc},"mode":4}}]}}"#,
                json_escape(&col.name)
            ));
            let node_idx = nodes_json.len();
            nodes_json.push(format!(
                r#"{{"mesh":{mesh_idx},"name":"{}"}}"#,
                json_escape(&col.name)
            ));
            scene_nodes.push(node_idx.to_string());
        }
    }

    // Full canonical LOD0 material slot list (alphaMode: "BLEND" when alpha < 1.0)
    let mut used_extensions = BTreeSet::new();
    let mats_json: Vec<String> = asset
        .materials
        .iter()
        .map(|m| {
            let color = m.color.map(|value| canon_f32(value.clamp(0.0, 1.0)));
            let mut mat = json!({
                "name": m.name,
                "pbrMetallicRoughness": {
                    "baseColorFactor": color,
                    "metallicFactor": m.metallic.clamp(0.0, 1.0),
                    "roughnessFactor": m.roughness.clamp(0.0, 1.0),
                }
            });
            if color[3] < 1.0 {
                mat["alphaMode"] = json!("BLEND");
            }
            if m.double_sided {
                mat["doubleSided"] = json!(true);
            }
            let mut extensions = serde_json::Map::new();
            let emissive = m.emissive.map(|value| value.clamp(0.0, 1.0));
            if m.emissive_strength > 0.0 && emissive.iter().any(|value| *value > 0.0) {
                mat["emissiveFactor"] = json!(emissive);
                if m.emissive_strength != 1.0 {
                    extensions.insert(
                        "KHR_materials_emissive_strength".to_owned(),
                        json!({"emissiveStrength": m.emissive_strength}),
                    );
                }
            }
            if m.transmission > 0.0 {
                extensions.insert(
                    "KHR_materials_transmission".to_owned(),
                    json!({"transmissionFactor": m.transmission.min(1.0)}),
                );
            }
            let ior = m.ior.clamp(1.0, 3.0);
            if ior != 1.5 {
                extensions.insert("KHR_materials_ior".to_owned(), json!({"ior": ior}));
            }
            if !extensions.is_empty() {
                used_extensions.extend(extensions.keys().cloned());
                mat["extensions"] = json!(extensions);
            }
            mat.to_string()
        })
        .collect();
    let extensions_json = if used_extensions.is_empty() {
        String::new()
    } else {
        format!(",\"extensionsUsed\":{}", json!(used_extensions))
    };

    pad4_bin(&mut bin);
    let mut json_bytes = format!(
        r#"{{"asset":{{"version":"2.0","generator":"forma-ue {}"}},"scene":0,"scenes":[{{"nodes":[{}]}}],"nodes":[{}],"meshes":[{}],"materials":[{}],"buffers":[{{"byteLength":{}}}],"bufferViews":[{}],"accessors":[{}]{extensions_json}}}"#,
        env!("CARGO_PKG_VERSION"),
        scene_nodes.join(","),
        nodes_json.join(","),
        meshes_json.join(","),
        mats_json.join(","),
        bin.len(),
        bviews.join(","),
        accs.join(","),
    )
    .into_bytes();

    // GLB 2.0: JSON padded with 0x20 spaces, BIN padded with 0x00 bytes to 4B boundary
    while (json_bytes.len() & 3) != 0 {
        json_bytes.push(b' ');
    }

    let total_len = 12 + 8 + json_bytes.len() + 8 + bin.len();
    if total_len > u32::MAX as usize
        || json_bytes.len() > u32::MAX as usize
        || bin.len() > u32::MAX as usize
    {
        return Err("GLB exceeds 4 GiB u32 container limit".into());
    }
    let mut out = Vec::with_capacity(total_len);
    out.extend_from_slice(&0x46546C67u32.to_le_bytes()); // "glTF"
    out.extend_from_slice(&2u32.to_le_bytes());
    out.extend_from_slice(&(total_len as u32).to_le_bytes());
    out.extend_from_slice(&(json_bytes.len() as u32).to_le_bytes());
    out.extend_from_slice(&0x4E4F534Au32.to_le_bytes()); // "JSON"
    out.extend_from_slice(&json_bytes);
    out.extend_from_slice(&(bin.len() as u32).to_le_bytes());
    out.extend_from_slice(&0x004E4942u32.to_le_bytes()); // "BIN\0"
    out.extend_from_slice(&bin);
    Ok(out)
}
