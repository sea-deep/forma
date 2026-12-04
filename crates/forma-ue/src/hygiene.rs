//! Hygiene utilities: canonicalization, SM_ naming, pivot shifting, scene merging,

use crate::PivotMode;
use forma_core::math::Vec3;
use forma_core::mesh::{Face, Material, PolyMesh};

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
