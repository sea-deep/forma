//! Hygiene utilities: canonicalization, SM_ naming, pivot shifting, scene merging,
//! semantic SOCKET_ extraction, and O(V+E) procedural RGBA8 vertex masks.

use crate::{CompiledSocket, PivotMode};
use forma_core::math::Vec3;
use forma_core::mesh::{edge_key, Face, Material, PolyMesh};
use forma_core::units::Unit;
use std::collections::{BTreeMap, BTreeSet};
use std::f64::consts::PI;
use std::sync::Arc;

#[inline]
pub fn canon_f32(x: f32) -> f32 {
    if x == 0.0 || !x.is_finite() {
        0.0
    } else {
        x
    }
}

/// Convert a single display sRGB channel `[0, 1]` to linear light (IEC 61966-2-1).
#[inline]
pub fn srgb_to_linear(c: f32) -> f32 {
    let c = canon_f32(c).clamp(0.0, 1.0);
    if c <= 0.04045 {
        c / 12.92
    } else {
        ((c + 0.055) / 1.055).powf(2.4)
    }
}

/// Convert display sRGB `[r, g, b]` + linear `alpha` into linear RGBA `[0, 1]`.
#[inline]
pub fn srgb_rgba_to_linear(rgba: [f32; 4]) -> [f32; 4] {
    [
        canon_f32(srgb_to_linear(rgba[0])),
        canon_f32(srgb_to_linear(rgba[1])),
        canon_f32(srgb_to_linear(rgba[2])),
        canon_f32(rgba[3]).clamp(0.0, 1.0),
    ]
}

pub fn aabb_vec3(pts: &[Vec3]) -> (Vec3, Vec3) {
    let mut mn = Vec3::new(f64::INFINITY, f64::INFINITY, f64::INFINITY);
    let mut mx = Vec3::new(f64::NEG_INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY);
    for &p in pts {
        mn.x = mn.x.min(p.x);
        mn.y = mn.y.min(p.y);
        mn.z = mn.z.min(p.z);
        mx.x = mx.x.max(p.x);
        mx.y = mx.y.max(p.y);
        mx.z = mx.z.max(p.z);
    }
    (mn, mx)
}

pub fn aabb_f32(pts: &[[f32; 3]]) -> ([f32; 3], [f32; 3]) {
    let mut mn = [f32::INFINITY; 3];
    let mut mx = [f32::NEG_INFINITY; 3];
    for p in pts {
        for k in 0..3 {
            let v = canon_f32(p[k]);
            mn[k] = mn[k].min(v);
            mx[k] = mx[k].max(v);
        }
    }
    (
        [canon_f32(mn[0]), canon_f32(mn[1]), canon_f32(mn[2])],
        [canon_f32(mx[0]), canon_f32(mx[1]), canon_f32(mx[2])],
    )
}

/// Validate that a `PolyMesh` has finite vertex positions, finite UVs, finite material
/// scalars, and in-bounds face vertex indices before compilation.
pub fn validate_mesh_inputs(mesh: &PolyMesh) -> Result<(), String> {
    if mesh.verts.is_empty() || mesh.faces.is_empty() {
        return Err("cannot compile empty mesh".into());
    }
    for (vi, v) in mesh.verts.iter().enumerate() {
        if !v.x.is_finite() || !v.y.is_finite() || !v.z.is_finite() {
            return Err(format!("non-finite vertex position at index {vi}"));
        }
    }
    let nv = mesh.verts.len();
    let nm = mesh.materials.len();
    for (fi, f) in mesh.faces.iter().enumerate() {
        if f.verts.len() < 3 {
            return Err(format!("face {fi} has fewer than 3 vertices"));
        }
        if (nm == 0 && f.mat_id != 0) || (nm > 0 && (f.mat_id as usize) >= nm) {
            return Err(format!(
                "face {fi} references out-of-bounds material {} >= {nm}",
                f.mat_id
            ));
        }
        for &vi in &f.verts {
            if vi >= nv {
                return Err(format!(
                    "face {fi} references out-of-bounds vertex {vi} >= {nv}"
                ));
            }
        }
        for (ci, &[u, v]) in f.uvs.iter().enumerate() {
            if !u.is_finite() || !v.is_finite() {
                return Err(format!("non-finite UV at face {fi} corner {ci}"));
            }
        }
    }
    for (mi, m) in mesh.materials.iter().enumerate() {
        if m.color.iter().any(|c| !c.is_finite())
            || !m.metallic.is_finite()
            || !m.roughness.is_finite()
            || m.emissive.iter().any(|c| !c.is_finite())
            || !m.emissive_strength.is_finite()
            || !m.transmission.is_finite()
            || !m.ior.is_finite()
        {
            return Err(format!("non-finite material parameter at slot {mi}"));
        }
    }
    Ok(())
}

#[inline]
pub fn zup_to_yup_pos(v: Vec3, scale: f64) -> [f32; 3] {
    [
        canon_f32((v.x * scale) as f32),
        canon_f32((v.z * scale) as f32),
        canon_f32((-v.y * scale) as f32),
    ]
}

#[inline]
pub fn zup_to_yup_dir(v: Vec3) -> [f32; 3] {
    let n = v.normalized();
    [
        canon_f32(n.x as f32),
        canon_f32(n.z as f32),
        canon_f32((-n.y) as f32),
    ]
}

pub fn normalize_sm_name(raw: &str, prefix_sm: bool) -> String {
    normalize_asset_name(raw, None, prefix_sm)
}

/// Sanitize an asset name and apply `name_prefix` (defaulting to `SM_` when `prefix_sm` is true
/// and `name_prefix` is `None`), avoiding double-prefixing.
pub fn normalize_asset_name(raw: &str, name_prefix: Option<&str>, prefix_sm: bool) -> String {
    let clean: String = raw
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
    let base = if trimmed.is_empty() {
        "FormaAsset"
    } else {
        trimmed
    };
    let prefix = match name_prefix {
        Some(p) => {
            let clean_p: String = p
                .chars()
                .map(|c| {
                    if c.is_ascii_alphanumeric() || c == '_' {
                        c
                    } else {
                        '_'
                    }
                })
                .collect();
            clean_p
        }
        None if prefix_sm => "SM_".to_string(),
        None => String::new(),
    };
    if !prefix.is_empty() && !base.starts_with(&prefix) {
        format!("{prefix}{base}")
    } else {
        base.to_string()
    }
}

/// Merge multiple named parts in Z-up space into one `PolyMesh`, preserving material tables,
/// per-part outward winding, shading configuration, and face tags deterministically.
pub fn merge_parts_zup(parts: &[(&str, &Arc<PolyMesh>)]) -> Result<PolyMesh, String> {
    if parts.is_empty() {
        return Err("cannot compile empty scene".into());
    }
    if parts.len() == 1 {
        return Ok((**parts[0].1).clone());
    }
    let mut out = PolyMesh::new();
    out.smooth_angle_deg = parts[0].1.smooth_angle_deg;
    out.weighted_normals = parts[0].1.weighted_normals;

    for &(_, mesh) in parts {
        let base_v = out.verts.len();
        let nv = mesh.verts.len();
        for (src_fi, f) in mesh.faces.iter().enumerate() {
            if f.verts.len() < 3 {
                return Err(format!("part face {src_fi} has fewer than 3 vertices"));
            }
            for &vi in &f.verts {
                if vi >= nv {
                    return Err(format!("part face {src_fi} references OOB vertex {vi}"));
                }
            }
        }
        let flip_part = mesh.signed_volume() < 0.0;
        out.verts.extend_from_slice(&mesh.verts);

        // Ensure default material slot exists if source has no materials while out does or vice versa
        let mut mat_remap: Vec<u16> = Vec::with_capacity(mesh.materials.len().max(1));
        if mesh.materials.is_empty() {
            let def_id = out.add_material(Material::default());
            mat_remap.push(def_id);
        } else {
            for m in &mesh.materials {
                mat_remap.push(out.add_material(m.clone()));
            }
        }

        for (src_fi, f) in mesh.faces.iter().enumerate() {
            let mut new_verts = f.verts.clone();
            let mut new_uvs = f.uvs.clone();
            if flip_part {
                new_verts.reverse();
                if new_uvs.len() == new_verts.len() {
                    new_uvs.reverse();
                }
            }
            for vi in &mut new_verts {
                *vi += base_v;
            }
            let fi = out.add_face_with_tags(new_verts, f.op_id, None, &f.tags);
            let new_face: &mut Face = &mut out.faces[fi];
            new_face.mat_id = if mesh.materials.is_empty() {
                if f.mat_id != 0 {
                    return Err(format!(
                        "part face {src_fi} references material {} on part with empty material table",
                        f.mat_id
                    ));
                }
                mat_remap[0]
            } else {
                *mat_remap.get(f.mat_id as usize).ok_or_else(|| {
                    format!(
                        "part face {src_fi} references out-of-bounds material {} >= {}",
                        f.mat_id,
                        mesh.materials.len()
                    )
                })?
            };
            new_face.uvs = new_uvs;
        }
    }
    Ok(out)
}

/// Compute pivot shift in Z-up model units (`BottomCenter`, `Corner`, or `Origin`/`Keep`).
pub fn compute_pivot_offset_zup(mesh: &PolyMesh, mode: PivotMode) -> Vec3 {
    if mesh.verts.is_empty() {
        return Vec3::ZERO;
    }
    match mode {
        PivotMode::Keep | PivotMode::Origin => Vec3::ZERO,
        PivotMode::BottomCenter => {
            let (min, max) = aabb_vec3(&mesh.verts);
            Vec3::new(-0.5 * (min.x + max.x), -0.5 * (min.y + max.y), -min.z)
        }
        PivotMode::Corner => {
            let (min, _) = aabb_vec3(&mesh.verts);
            Vec3::new(-min.x, -min.y, -min.z)
        }
    }
}

pub fn shift_mesh_zup(mesh: &mut PolyMesh, delta: Vec3) {
    if delta.len_sq() == 0.0 {
        return;
    }
    for v in &mut mesh.verts {
        *v += delta;
    }
}

/// Concave-safe triangulation returning local corner triples `[c0, c1, c2]` into `mesh.faces[fi].verts`.
pub(crate) fn triangulate_corners_safe(mesh: &PolyMesh, fi: usize) -> Vec<[usize; 3]> {
    let fv = &mesh.faces[fi].verts;
    let k = fv.len();
    if k < 3 {
        return Vec::new();
    }
    if k == 3 {
        return vec![[0, 1, 2]];
    }
    if k == 4 {
        let n = mesh.face_normal(fi);
        let v = [
            mesh.verts[fv[0]],
            mesh.verts[fv[1]],
            mesh.verts[fv[2]],
            mesh.verts[fv[3]],
        ];
        // Check if any vertex is reflex (sign of corner cross against face normal < 0)
        let mut reflex = None;
        for i in 0..4 {
            let a = v[(i + 3) % 4];
            let b = v[i];
            let c = v[(i + 1) % 4];
            if (b - a).cross(c - b).dot(n) < -1e-12 {
                reflex = Some(i);
                break;
            }
        }
        if let Some(r) = reflex {
            let opp = (r + 2) % 4;
            let n1 = (r + 1) % 4;
            let n3 = (r + 3) % 4;
            return vec![[r, n1, opp], [r, opp, n3]];
        }
        // Convex quad: choose the shorter diagonal
        let d02 = (v[0] - v[2]).len_sq();
        let d13 = (v[1] - v[3]).len_sq();
        return if d02 <= d13 {
            vec![[0, 1, 2], [0, 2, 3]]
        } else {
            vec![[1, 2, 3], [1, 3, 0]]
        };
    }

    // Collinear-safe ear-clipping over local corners 0..k
    let normal = mesh.face_normal(fi);
    if normal.len_sq() > 1e-18 {
        let u_axis = if normal.x.abs() < 0.9 {
            normal.cross(Vec3::X).normalized()
        } else {
            normal.cross(Vec3::Y).normalized()
        };
        let v_axis = normal.cross(u_axis).normalized();
        let origin = mesh.verts[fv[0]];
        let pts2d: Vec<[f64; 2]> = fv
            .iter()
            .map(|&vi| {
                let d = mesh.verts[vi] - origin;
                [d.dot(u_axis), d.dot(v_axis)]
            })
            .collect();
        let orient = |a: usize, b: usize, c: usize| -> f64 {
            (pts2d[b][0] - pts2d[a][0]) * (pts2d[c][1] - pts2d[a][1])
                - (pts2d[b][1] - pts2d[a][1]) * (pts2d[c][0] - pts2d[a][0])
        };
        let in_tri = |p: usize, a: usize, b: usize, c: usize| -> bool {
            let s0 = orient(a, b, p);
            let s1 = orient(b, c, p);
            let s2 = orient(c, a, p);
            s0 >= -1e-12 && s1 >= -1e-12 && s2 >= -1e-12
        };

        let mut poly: Vec<usize> = (0..k).collect();
        let mut out = Vec::with_capacity(k - 2);
        let mut guard = k * k + 8;
        while poly.len() > 3 && guard > 0 {
            guard -= 1;
            let m = poly.len();
            let mut clipped = false;
            // Pass 1: strictly convex ear; Pass 2: allow collinear ear (cross >= -1e-12)
            for tol in [1e-12, -1e-12] {
                for i in 0..m {
                    let prev = poly[(i + m - 1) % m];
                    let curr = poly[i];
                    let next = poly[(i + 1) % m];
                    let cr = orient(prev, curr, next);
                    if cr <= tol {
                        continue;
                    }
                    let any_in = poly.iter().copied().any(|vj| {
                        vj != prev
                            && vj != curr
                            && vj != next
                            && cr > 1e-12
                            && in_tri(vj, prev, curr, next)
                    });
                    if !any_in {
                        if cr > 1e-12 {
                            out.push([prev, curr, next]);
                        }
                        poly.remove(i);
                        clipped = true;
                        break;
                    }
                }
                if clipped {
                    break;
                }
            }
            if !clipped {
                return mesh.triangulate_face_corners(fi);
            }
        }
        if poly.len() == 3 && orient(poly[0], poly[1], poly[2]) > 1e-12 {
            out.push([poly[0], poly[1], poly[2]]);
        }
        if !out.is_empty() {
            return out;
        }
    }
    mesh.triangulate_face_corners(fi)
}

#[inline]
pub(crate) fn socket_yup_to_zup(q_xyzw: [f32; 4]) -> [f32; 4] {
    // Apply the world basis change on the left. Socket-local +Z stays the
    // attachment normal in both the manifest and the USD marker.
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
        canon_f32((s * (w + x)) as f32),
        canon_f32((s * (y - z)) as f32),
        canon_f32((s * (y + z)) as f32),
        canon_f32((s * (w - x)) as f32),
    ]
}

/// Extract semantic `SOCKET_<MeshName>_<Tag>` transforms (meters, Y-up RH) from `Face.tags`.
pub fn extract_sockets(
    mesh: &PolyMesh,
    asset_name: &str,
    tags: &[String],
    unit: Unit,
) -> Vec<CompiledSocket> {
    if tags.is_empty() || mesh.faces.is_empty() {
        return Vec::new();
    }
    let scale = unit.meters_per_unit();
    let mut sorted_tags: Vec<String> = tags
        .iter()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .collect();
    sorted_tags.sort();
    sorted_tags.dedup();

    let mut out = Vec::new();
    let mut names = BTreeSet::new();
    for tag in sorted_tags {
        let mut area_sum = 0.0f64;
        let mut center_acc = Vec3::ZERO;
        let mut normal_acc = Vec3::ZERO;
        let mut pts: Vec<Vec3> = Vec::new();
        for (fi, f) in mesh.faces.iter().enumerate() {
            if !f.has_tag(&tag) {
                continue;
            }
            let area = mesh.face_area(fi);
            if area <= 1e-12 {
                continue;
            }
            let n = mesh.face_normal(fi);
            let c = mesh.face_centroid(fi);
            area_sum += area;
            center_acc += c * area;
            normal_acc += n * area;
            for &vi in &f.verts {
                pts.push(mesh.verts[vi]);
            }
        }
        if area_sum <= 1e-12 {
            continue;
        }
        let origin_zup = center_acc * (1.0 / area_sum);
        let z_dir = if normal_acc.len_sq() > 1e-12 {
            normal_acc.normalized()
        } else {
            Vec3::Z
        };
        let z_yup = Vec3::new(z_dir.x, z_dir.z, -z_dir.y).normalized();

        // Build deterministic tangent basis in Y-up RH
        let ref_up = if z_yup.y.abs() < 0.9 {
            Vec3::Y
        } else {
            Vec3::X
        };
        let mut x_yup = ref_up.cross(z_yup).normalized();
        if !pts.is_empty() {
            // Pick principal 2D spread direction in the tag plane if non-isotropic
            let mut cxx = 0.0;
            let mut cxy = 0.0;
            let mut cyy = 0.0;
            let y_tmp = z_yup.cross(x_yup).normalized();
            for p in &pts {
                let d = *p - origin_zup;
                let dyup = Vec3::new(d.x, d.z, -d.y);
                let px = dyup.dot(x_yup);
                let py = dyup.dot(y_tmp);
                cxx += px * px;
                cxy += px * py;
                cyy += py * py;
            }
            if (cxx - cyy).abs() + 2.0 * cxy.abs() > 1e-8 {
                let theta = 0.5 * (2.0 * cxy).atan2(cxx - cyy);
                x_yup = (x_yup * theta.cos() + y_tmp * theta.sin()).normalized();
            }
        }
        let y_yup = z_yup.cross(x_yup).normalized();
        let rot = basis_to_quat_xyzw(x_yup, y_yup, z_yup);

        let suffix = normalize_asset_name(&tag, None, false);
        let base = format!("SOCKET_{asset_name}_{suffix}");
        let mut name = base.clone();
        let mut duplicate = 1;
        while !names.insert(name.clone()) {
            name = format!("{base}_{duplicate:02}");
            duplicate += 1;
        }
        out.push(CompiledSocket {
            name,
            translation: zup_to_yup_pos(origin_zup, scale),
            rotation_xyzw: rot,
        });
    }
    out
}

fn basis_to_quat_xyzw(x: Vec3, y: Vec3, z: Vec3) -> [f32; 4] {
    // 3x3 rotation matrix columns: x, y, z
    let m00 = x.x;
    let m01 = y.x;
    let m02 = z.x;
    let m10 = x.y;
    let m11 = y.y;
    let m12 = z.y;
    let m20 = x.z;
    let m21 = y.z;
    let m22 = z.z;
    let trace = m00 + m11 + m22;
    let (qx, qy, qz, qw) = if trace > 0.0 {
        let s = (trace + 1.0).sqrt() * 2.0;
        ((m21 - m12) / s, (m02 - m20) / s, (m10 - m01) / s, 0.25 * s)
    } else if m00 > m11 && m00 > m22 {
        let s = (1.0 + m00 - m11 - m22).sqrt() * 2.0;
        (0.25 * s, (m01 + m10) / s, (m02 + m20) / s, (m21 - m12) / s)
    } else if m11 > m22 {
        let s = (1.0 + m11 - m00 - m22).sqrt() * 2.0;
        ((m01 + m10) / s, 0.25 * s, (m12 + m21) / s, (m02 - m20) / s)
    } else {
        let s = (1.0 + m22 - m00 - m11).sqrt() * 2.0;
        ((m02 + m20) / s, (m12 + m21) / s, 0.25 * s, (m10 - m01) / s)
    };
    let len = (qx * qx + qy * qy + qz * qz + qw * qw).sqrt().max(1e-12);
    [
        canon_f32((qx / len) as f32),
        canon_f32((qy / len) as f32),
        canon_f32((qz / len) as f32),
        canon_f32((qw / len) as f32),
    ]
}

/// Compute linear RGBA masks for cavity, edge wear, height and component variation.
pub fn compute_vertex_masks(mesh: &PolyMesh) -> Vec<[u8; 4]> {
    let nv = mesh.verts.len();
    if nv == 0 || mesh.faces.is_empty() {
        return Vec::new();
    }
    let face_n: Vec<Vec3> = (0..mesh.faces.len())
        .map(|fi| mesh.face_normal(fi))
        .collect();
    let mut edge_faces: BTreeMap<(usize, usize), Vec<usize>> = BTreeMap::new();
    for (fi, f) in mesh.faces.iter().enumerate() {
        let k = f.verts.len();
        if k < 3 {
            continue;
        }
        for i in 0..k {
            let a = f.verts[i];
            let b = f.verts[(i + 1) % k];
            if a < nv && b < nv {
                edge_faces.entry(edge_key(a, b)).or_default().push(fi);
            }
        }
    }

    let mut convex_acc = vec![0.0f64; nv];
    let mut concave_acc = vec![0.0f64; nv];
    let mut edge_cnt = vec![0usize; nv];

    for (&(a, b), fis) in &edge_faces {
        if fis.len() != 2 {
            continue;
        }
        let n0 = face_n[fis[0]];
        let n1 = face_n[fis[1]];
        if n0.len_sq() < 1e-18 || n1.len_sq() < 1e-18 {
            continue;
        }
        let dot = n0.dot(n1).clamp(-1.0, 1.0);
        let angle = dot.acos();
        // Determine convexity via vector from face 0 centroid to face 1 centroid
        let c0 = mesh.face_centroid(fis[0]);
        let c1 = mesh.face_centroid(fis[1]);
        let convex = n0.dot(c1 - c0) < 0.0;
        for v in [a, b] {
            if convex {
                convex_acc[v] += angle;
            } else {
                concave_acc[v] += angle;
            }
            edge_cnt[v] += 1;
        }
    }

    let mut min_z = f64::INFINITY;
    let mut max_z = f64::NEG_INFINITY;
    for &v in &mesh.verts {
        min_z = min_z.min(v.z);
        max_z = max_z.max(v.z);
    }
    let inv_h = 1.0 / (max_z - min_z).max(1e-6);

    let mut components: Vec<_> = (0..nv).collect();
    for &(a, b) in edge_faces.keys() {
        let root_a = component_root(&mut components, a);
        let root_b = component_root(&mut components, b);
        components[root_a.max(root_b)] = root_a.min(root_b);
    }

    (0..nv)
        .map(|vi| {
            let cnt = edge_cnt[vi].max(1) as f64;
            let wear = (convex_acc[vi] / cnt / (0.65 * PI)).clamp(0.0, 1.0);
            let cavity = (concave_acc[vi] / cnt / (0.65 * PI)).clamp(0.0, 1.0);
            let component = component_root(&mut components, vi) as u64;
            let blend = component
                .wrapping_add(1)
                .wrapping_mul(0x9E37_79B9_7F4A_7C15)
                >> 56;
            let grad = ((mesh.verts[vi].z - min_z) * inv_h).clamp(0.0, 1.0);
            [
                (cavity * 255.0).round() as u8,
                (wear * 255.0).round() as u8,
                (grad * 255.0).round() as u8,
                blend as u8,
            ]
        })
        .collect()
}

fn component_root(parent: &mut [usize], mut vertex: usize) -> usize {
    while parent[vertex] != vertex {
        parent[vertex] = parent[parent[vertex]];
        vertex = parent[vertex];
    }
    vertex
}
