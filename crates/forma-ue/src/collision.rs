//! Deterministic f64 3D QuickHull, UBX_ fast-path, Chaos budget enforcement,
//! and Tier 2 concave decomposition dispatch.

mod decompose;

use crate::hygiene::{aabb_f32, aabb_vec3, canon_f32, triangulate_corners_safe, zup_to_yup_pos};
pub use crate::CollisionMode;
use crate::{ColliderKind, CollisionConfig, CompiledCollider, DiagLevel, Diagnostic};
use decompose::{decompose_components_within_budget, tri_soup_volume_zup, DecompInput};
use forma_core::math::Vec3;
use forma_core::mesh::PolyMesh;
use forma_core::units::Unit;
use std::collections::{BTreeMap, BTreeSet, VecDeque};

pub(crate) type HullEntry = (Vec<Vec3>, Vec<[usize; 3]>, f64);

#[derive(Debug, Clone)]
struct HullFace {
    verts: [usize; 3],
    normal: Vec3,
    d: f64,
    alive: bool,
    outside: Vec<usize>,
}

impl HullFace {
    fn from_verts(pts: &[Vec3], a: usize, b: usize, c: usize) -> Option<Self> {
        let va = pts[a];
        let vb = pts[b];
        let vc = pts[c];
        let n = (vb - va).cross(vc - va);
        let len = n.len();
        if !len.is_finite() || len <= 1e-14 {
            return None;
        }
        let normal = n * (1.0 / len);
        let d = -normal.dot(va);
        Some(Self {
            verts: [a, b, c],
            normal,
            d,
            alive: true,
            outside: Vec::new(),
        })
    }

    #[inline]
    fn signed_dist(&self, p: Vec3) -> f64 {
        self.normal.dot(p) + self.d
    }
}

/// Signed volume of an indexed triangle mesh (positive for outward CCW winding).
pub(crate) fn raw_signed_mesh_volume(verts: &[Vec3], tris: &[[usize; 3]]) -> f64 {
    if verts.is_empty() || tris.is_empty() {
        return 0.0;
    }
    let origin = verts[0];
    let mut vol6 = 0.0f64;
    for &[a, b, c] in tris {
        let va = verts[a] - origin;
        let vb = verts[b] - origin;
        let vc = verts[c] - origin;
        vol6 += va.dot(vb.cross(vc));
    }
    vol6 / 6.0
}

pub(crate) fn signed_mesh_volume(verts: &[Vec3], tris: &[[usize; 3]]) -> f64 {
    raw_signed_mesh_volume(verts, tris).abs()
}

fn quant_key_step(v: Vec3, step: f64) -> [i64; 3] {
    let inv = 1.0 / step.max(1e-12);
    [
        (v.x * inv).round() as i64,
        (v.y * inv).round() as i64,
        (v.z * inv).round() as i64,
    ]
}

/// Verify that a Z-up indexed triangle mesh is a true closed 2-manifold, outward-wound, convex hull.
pub fn verify_closed_outward_convex_hull_zup(
    verts: &[Vec3],
    tris: &[[usize; 3]],
) -> Result<(), String> {
    if verts.len() < 4 || tris.len() < 4 {
        return Err(format!(
            "hull requires >= 4 vertices and >= 4 triangles (got V={}, F={})",
            verts.len(),
            tris.len()
        ));
    }
    for (vi, &v) in verts.iter().enumerate() {
        if !v.x.is_finite() || !v.y.is_finite() || !v.z.is_finite() {
            return Err(format!("non-finite hull vertex at index {vi}"));
        }
    }

    let mut used = vec![false; verts.len()];
    let mut dir_edges: BTreeSet<(usize, usize)> = BTreeSet::new();
    for (ti, &[a, b, c]) in tris.iter().enumerate() {
        if a >= verts.len() || b >= verts.len() || c >= verts.len() {
            return Err(format!("hull triangle {ti} has out-of-bounds index"));
        }
        if a == b || b == c || c == a {
            return Err(format!("hull triangle {ti} is degenerate"));
        }
        used[a] = true;
        used[b] = true;
        used[c] = true;
        for &(u, v) in &[(a, b), (b, c), (c, a)] {
            if !dir_edges.insert((u, v)) {
                return Err(format!("duplicate directed edge ({u}, {v}) in hull"));
            }
        }
    }
    if used.iter().any(|&u| !u) {
        return Err("hull contains unreferenced vertices".into());
    }
    for &(u, v) in &dir_edges {
        if !dir_edges.contains(&(v, u)) {
            return Err(format!("open boundary edge ({u}, {v}) in hull"));
        }
    }
    // Single closed genus-0 2-manifold shell via Euler characteristic V - E + F == 2
    let e_count = dir_edges.len() / 2;
    let euler = verts.len() as isize - e_count as isize + tris.len() as isize;
    if euler != 2 {
        return Err(format!(
            "hull is not a single genus-0 closed 2-manifold (V={}, E={e_count}, F={}, chi={euler})",
            verts.len(),
            tris.len()
        ));
    }

    let signed_vol = raw_signed_mesh_volume(verts, tris);
    if !signed_vol.is_finite() || signed_vol <= 0.0 {
        return Err(format!(
            "hull has inward or zero signed volume ({signed_vol})"
        ));
    }

    let (mn, mx) = aabb_vec3(verts);
    let diag = (mx - mn).len();
    let convex_tol = (1e-5_f64).max(1e-5 * diag);
    let area_eps = (1e-12 * diag * diag).max(1e-16);
    for (ti, &[a, b, c]) in tris.iter().enumerate() {
        let va = verts[a];
        let n = (verts[b] - va).cross(verts[c] - va);
        let nl = n.len();
        if nl <= area_eps {
            continue;
        }
        let un = n * (1.0 / nl);
        for (vi, &vp) in verts.iter().enumerate() {
            let d = un.dot(vp - va);
            if d > convex_tol {
                return Err(format!(
                    "hull triangle {ti} violates convexity for vertex {vi}: dist={d:.6} > {convex_tol:.6}"
                ));
            }
        }
    }
    Ok(())
}

/// Verify a compiled Y-up f32 collider for closed 2-manifoldness, outward winding, and convexity
/// matching `verify.rs` tolerances.
pub fn verify_compiled_collider(col: &CompiledCollider) -> Result<(), String> {
    if col.positions.len() < 4 || col.indices.len() < 12 || col.indices.len() % 3 != 0 {
        return Err(format!("{}: invalid collider vertex/index count", col.name));
    }
    let pts: Vec<Vec3> = col
        .positions
        .iter()
        .map(|p| Vec3::new(p[0] as f64, p[1] as f64, p[2] as f64))
        .collect();
    let tris: Vec<[usize; 3]> = col
        .indices
        .chunks_exact(3)
        .map(|tri| [tri[0] as usize, tri[1] as usize, tri[2] as usize])
        .collect();
    verify_closed_outward_convex_hull_zup(&pts, &tris)?;

    let (cmin, cmax) = aabb_f32(&col.positions);
    let diag = (((cmax[0] - cmin[0]) as f64).powi(2)
        + ((cmax[1] - cmin[1]) as f64).powi(2)
        + ((cmax[2] - cmin[2]) as f64).powi(2))
    .sqrt();
    let convex_tol = (1e-4_f64).max(1e-5 * diag);
    for &[a, b, c] in &tris {
        let va = pts[a];
        let vb = pts[b];
        let vc = pts[c];
        let n = (vb - va).cross(vc - va);
        let nl = n.len();
        if nl > 1e-10 {
            let un = n * (1.0 / nl);
            for &vp in &pts {
                if un.dot(vp - va) > convex_tol {
                    return Err(format!(
                        "{}: failed f32 half-space convexity check",
                        col.name
                    ));
                }
            }
        }
    }
    Ok(())
}

fn verify_yup_f32_hull(verts_zup: &[Vec3], tris: &[[usize; 3]]) -> bool {
    let f32_pts: Vec<Vec3> = verts_zup
        .iter()
        .map(|&v| {
            let p = zup_to_yup_pos(v, 1.0);
            Vec3::new(p[0] as f64, p[1] as f64, p[2] as f64)
        })
        .collect();
    if verify_closed_outward_convex_hull_zup(&f32_pts, tris).is_err() {
        return false;
    }
    let (mn, mx) = aabb_vec3(&f32_pts);
    let diag = (mx - mn).len();
    let convex_tol = (1e-4_f64).max(1e-5 * diag);
    for &[a, b, c] in tris {
        let va = f32_pts[a];
        let n = (f32_pts[b] - va).cross(f32_pts[c] - va);
        let nl = n.len();
        if nl > 1e-10 {
            let un = n * (1.0 / nl);
            for &vp in &f32_pts {
                if un.dot(vp - va) > convex_tol {
                    return false;
                }
            }
        }
    }
    true
}

/// Pure-Rust f64 incremental 3D QuickHull returning outward-CCW `(verts_zup, tris)`.
pub fn quickhull_3d(raw_pts: &[Vec3]) -> Option<(Vec<Vec3>, Vec<[usize; 3]>)> {
    if raw_pts.len() < 4
        || raw_pts
            .iter()
            .any(|p| !p.x.is_finite() || !p.y.is_finite() || !p.z.is_finite())
    {
        return None;
    }

    let (raw_min, raw_max) = aabb_vec3(raw_pts);
    let raw_diag = (raw_max - raw_min).len();
    if !raw_diag.is_finite() || raw_diag <= 1e-10 {
        return None;
    }
    let dedup_step = (raw_diag * 1e-5).max(1e-9);

    let mut unique_map: BTreeMap<[i64; 3], Vec3> = BTreeMap::new();
    for &p in raw_pts {
        unique_map.entry(quant_key_step(p, dedup_step)).or_insert(p);
    }
    let pts: Vec<Vec3> = unique_map.into_values().collect();
    if pts.len() < 4 {
        return None;
    }

    let (min, max) = aabb_vec3(&pts);
    let diag = (max - min).len();
    if !diag.is_finite() || diag <= 1e-10 {
        return None;
    }
    let eps = (1e-7 * diag).max(1e-11);
    let vis_eps = (1e-11 * diag).max(1e-14);

    // Pick 6 extremal points
    let mut ext = [0usize; 6];
    for (i, &p) in pts.iter().enumerate() {
        if p.x < pts[ext[0]].x {
            ext[0] = i;
        }
        if p.x > pts[ext[1]].x {
            ext[1] = i;
        }
        if p.y < pts[ext[2]].y {
            ext[2] = i;
        }
        if p.y > pts[ext[3]].y {
            ext[3] = i;
        }
        if p.z < pts[ext[4]].z {
            ext[4] = i;
        }
        if p.z > pts[ext[5]].z {
            ext[5] = i;
        }
    }

    // Widest pair among extremal candidates
    let mut i0 = ext[0];
    let mut i1 = ext[1];
    let mut best_d2 = -1.0f64;
    for &a in &ext {
        for &b in &ext {
            if a >= b {
                continue;
            }
            let d2 = (pts[b] - pts[a]).len_sq();
            if d2 > best_d2 {
                best_d2 = d2;
                i0 = a;
                i1 = b;
            }
        }
    }
    if best_d2 <= eps * eps {
        return None;
    }

    // Farthest point from line (i0, i1)
    let line_dir = (pts[i1] - pts[i0]).normalized();
    let mut i2 = usize::MAX;
    let mut best_line_d2 = eps * eps;
    for (i, &p) in pts.iter().enumerate() {
        if i == i0 || i == i1 {
            continue;
        }
        let d = (p - pts[i0]).cross(line_dir).len_sq();
        if d > best_line_d2 {
            best_line_d2 = d;
            i2 = i;
        }
    }
    if i2 == usize::MAX {
        return None;
    }

    // Farthest point from plane (i0, i1, i2)
    let tri_n = (pts[i1] - pts[i0]).cross(pts[i2] - pts[i0]).normalized();
    let mut i3 = usize::MAX;
    let mut best_plane_d = eps;
    for (i, &p) in pts.iter().enumerate() {
        if i == i0 || i == i1 || i == i2 {
            continue;
        }
        let d = tri_n.dot(p - pts[i0]).abs();
        if d > best_plane_d {
            best_plane_d = d;
            i3 = i;
        }
    }
    if i3 == usize::MAX {
        return None;
    }

    // Ensure initial tetrahedron orientation: i3 strictly behind (i0, i1, i2)
    let (a, b, c, d_idx) = if tri_n.dot(pts[i3] - pts[i0]) > 0.0 {
        (i0, i2, i1, i3)
    } else {
        (i0, i1, i2, i3)
    };

    let mut faces: Vec<HullFace> = Vec::new();
    for &(u, v, w) in &[(a, b, c), (a, d_idx, b), (b, d_idx, c), (c, d_idx, a)] {
        faces.push(HullFace::from_verts(&pts, u, v, w)?);
    }

    for (pi, &p) in pts.iter().enumerate() {
        if pi == a || pi == b || pi == c || pi == d_idx {
            continue;
        }
        let mut best_f = None;
        let mut best_dist = eps;
        for (fi, f) in faces.iter().enumerate() {
            let sd = f.signed_dist(p);
            if sd > best_dist {
                best_dist = sd;
                best_f = Some(fi);
            }
        }
        if let Some(fi) = best_f {
            faces[fi].outside.push(pi);
        }
    }

    let max_iters = pts.len() * 4 + 32;
    let mut completed = false;
    for _ in 0..max_iters {
        let mut chosen_fi = None;
        let mut chosen_pi = 0usize;
        let mut best_dist = eps;
        for (fi, f) in faces.iter().enumerate() {
            if !f.alive || f.outside.is_empty() {
                continue;
            }
            for &pi in &f.outside {
                let sd = f.signed_dist(pts[pi]);
                if sd > best_dist + 1e-13 * diag {
                    best_dist = sd;
                    chosen_fi = Some(fi);
                    chosen_pi = pi;
                }
            }
        }
        let Some(seed_fi) = chosen_fi else {
            completed = true;
            break;
        };
        let apex = chosen_pi;
        let apex_p = pts[apex];

        let mut edge_to_face: BTreeMap<(usize, usize), usize> = BTreeMap::new();
        for (fi, f) in faces.iter().enumerate() {
            if !f.alive {
                continue;
            }
            for k in 0..3 {
                edge_to_face.insert((f.verts[k], f.verts[(k + 1) % 3]), fi);
            }
        }

        let mut visible: BTreeSet<usize> = BTreeSet::new();
        let mut queue = VecDeque::new();
        visible.insert(seed_fi);
        queue.push_back(seed_fi);

        while let Some(fi) = queue.pop_front() {
            let f = &faces[fi];
            for k in 0..3 {
                let u = f.verts[k];
                let v = f.verts[(k + 1) % 3];
                if let Some(&nbr) = edge_to_face.get(&(v, u)) {
                    if !visible.contains(&nbr) && faces[nbr].signed_dist(apex_p) > vis_eps {
                        visible.insert(nbr);
                        queue.push_back(nbr);
                    }
                }
            }
        }

        let mut horizon_edges: Vec<(usize, usize)> = Vec::new();
        for &fi in &visible {
            let f = &faces[fi];
            for k in 0..3 {
                let u = f.verts[k];
                let v = f.verts[(k + 1) % 3];
                let twin_vis = edge_to_face
                    .get(&(v, u))
                    .is_some_and(|nbr| visible.contains(nbr));
                if !twin_vis {
                    horizon_edges.push((u, v));
                }
            }
        }

        let mut out_deg: BTreeMap<usize, usize> = BTreeMap::new();
        let mut in_deg: BTreeMap<usize, usize> = BTreeMap::new();
        let mut horizon_next: BTreeMap<usize, usize> = BTreeMap::new();
        for &(u, v) in &horizon_edges {
            *out_deg.entry(u).or_default() += 1;
            *in_deg.entry(v).or_default() += 1;
            horizon_next.insert(u, v);
        }
        let mut single_cycle = !horizon_edges.is_empty()
            && out_deg.values().all(|&d| d == 1)
            && in_deg.values().all(|&d| d == 1)
            && out_deg.keys().eq(in_deg.keys());
        if single_cycle {
            let start = horizon_edges[0].0;
            let mut curr = start;
            let mut steps = 0usize;
            while steps < horizon_edges.len() {
                let Some(&nxt) = horizon_next.get(&curr) else {
                    break;
                };
                curr = nxt;
                steps += 1;
                if curr == start {
                    break;
                }
            }
            single_cycle = curr == start && steps == horizon_edges.len();
        }

        let mut new_faces_buf: Vec<HullFace> = Vec::with_capacity(horizon_edges.len());
        if single_cycle {
            for &(u, v) in &horizon_edges {
                if let Some(nf) = HullFace::from_verts(&pts, u, v, apex) {
                    new_faces_buf.push(nf);
                } else {
                    new_faces_buf.clear();
                    break;
                }
            }
        }

        if !single_cycle || new_faces_buf.is_empty() {
            for f in &mut faces {
                if f.alive {
                    f.outside.retain(|&pi| pi != apex);
                }
            }
            continue;
        }

        let mut orphaned: Vec<usize> = Vec::new();
        for &fi in &visible {
            let f = &mut faces[fi];
            f.alive = false;
            orphaned.append(&mut f.outside);
        }

        let mut new_face_ids = Vec::with_capacity(new_faces_buf.len());
        for nf in new_faces_buf {
            let nfi = faces.len();
            faces.push(nf);
            new_face_ids.push(nfi);
        }

        orphaned.sort_unstable();
        orphaned.dedup();
        for pi in orphaned {
            if pi == apex {
                continue;
            }
            let p = pts[pi];
            let mut best_nf = None;
            let mut best_d = eps;
            for &nfi in &new_face_ids {
                let sd = faces[nfi].signed_dist(p);
                if sd > best_d {
                    best_d = sd;
                    best_nf = Some(nfi);
                }
            }
            if let Some(nfi) = best_nf {
                faces[nfi].outside.push(pi);
            }
        }
    }

    let mut remap: BTreeMap<usize, usize> = BTreeMap::new();
    let mut out_verts: Vec<Vec3> = Vec::new();
    let mut out_tris: Vec<[usize; 3]> = Vec::new();
    for f in &faces {
        if !f.alive {
            continue;
        }
        let mut tri = [0usize; 3];
        for (dst, &vi) in tri.iter_mut().zip(&f.verts) {
            let new_vi = *remap.entry(vi).or_insert_with(|| {
                let idx = out_verts.len();
                out_verts.push(pts[vi]);
                idx
            });
            *dst = new_vi;
        }
        out_tris.push(tri);
    }
    if !completed || out_tris.len() < 4 {
        return None;
    }
    if verify_closed_outward_convex_hull_zup(&out_verts, &out_tris).is_err() {
        return None;
    }
    Some((out_verts, out_tris))
}

/// Build an 8-vertex outward-CCW cuboid in Z-up space for the given right-handed orthonormal `basis`.
fn make_oriented_cuboid_zup(
    mut basis: [Vec3; 3],
    mut mn: [f64; 3],
    mut mx: [f64; 3],
    min_thickness: f64,
) -> (Vec<Vec3>, Vec<[usize; 3]>) {
    if basis[0].cross(basis[1]).dot(basis[2]) < 0.0 {
        basis[2] = -basis[2];
        let old_mn = mn[2];
        mn[2] = -mx[2];
        mx[2] = -old_mn;
    }
    let min_t = min_thickness.max(0.002);
    for k in 0..3 {
        if mx[k] - mn[k] < min_t {
            let mid = 0.5 * (mn[k] + mx[k]);
            mn[k] = mid - 0.5 * min_t;
            mx[k] = mid + 0.5 * min_t;
        }
    }
    let c = |sx: f64, sy: f64, sz: f64| -> Vec3 { basis[0] * sx + basis[1] * sy + basis[2] * sz };
    let verts = vec![
        c(mn[0], mn[1], mn[2]), // 0
        c(mx[0], mn[1], mn[2]), // 1
        c(mx[0], mx[1], mn[2]), // 2
        c(mn[0], mx[1], mn[2]), // 3
        c(mn[0], mn[1], mx[2]), // 4
        c(mx[0], mn[1], mx[2]), // 5
        c(mx[0], mx[1], mx[2]), // 6
        c(mn[0], mx[1], mx[2]), // 7
    ];
    let tris = vec![
        [0, 2, 1],
        [0, 3, 2], // -Z
        [4, 5, 6],
        [4, 6, 7], // +Z
        [0, 1, 5],
        [0, 5, 4], // -Y
        [2, 3, 7],
        [2, 7, 6], // +Y
        [0, 4, 7],
        [0, 7, 3], // -X
        [1, 2, 6],
        [1, 6, 5], // +X
    ];
    (verts, tris)
}

/// Build an 8-vertex outward-CCW AABB collider in Z-up space with guaranteed minimum thickness.
fn make_aabb_cuboid_zup(min: Vec3, max: Vec3, min_thickness: f64) -> (Vec<Vec3>, Vec<[usize; 3]>) {
    make_oriented_cuboid_zup(
        [Vec3::X, Vec3::Y, Vec3::Z],
        [min.x, min.y, min.z],
        [max.x, max.y, max.z],
        min_thickness,
    )
}

/// Pad points along any PCA axis narrower than `min_thickness` so Chaos never receives a
/// degenerate sheet/sliver hull.
fn enforce_min_thickness_zup(pts: &[Vec3], min_thickness: f64) -> Vec<Vec3> {
    if pts.is_empty() || min_thickness <= 0.0 {
        return pts.to_vec();
    }
    let axes = pca_orthonormal_basis(pts);
    let mut need_pad = false;
    let mut mn = [f64::INFINITY; 3];
    let mut mx = [f64::NEG_INFINITY; 3];
    for &p in pts {
        for k in 0..3 {
            let v = p.dot(axes[k]);
            mn[k] = mn[k].min(v);
            mx[k] = mx[k].max(v);
        }
    }
    for k in 0..3 {
        if mx[k] - mn[k] < min_thickness {
            need_pad = true;
        }
    }
    if !need_pad {
        return pts.to_vec();
    }
    let mut out = Vec::with_capacity(pts.len() * 2);
    for &p in pts {
        out.push(p);
        for k in 0..3 {
            let span = mx[k] - mn[k];
            if span < min_thickness {
                let extra = 0.5 * (min_thickness - span);
                out.push(p + axes[k] * extra);
                out.push(p - axes[k] * extra);
            }
        }
    }
    out
}

/// Deterministic 3x3 symmetric Jacobi eigensolver returning right-handed orthonormal PCA basis.
pub(crate) fn pca_orthonormal_basis(pts: &[Vec3]) -> [Vec3; 3] {
    let default = [Vec3::X, Vec3::Y, Vec3::Z];
    if pts.len() < 3 {
        return default;
    }
    let n = pts.len() as f64;
    let mut mean = Vec3::ZERO;
    for &p in pts {
        mean += p;
    }
    mean = mean * (1.0 / n);

    let mut a = [[0.0f64; 3]; 3];
    for &p in pts {
        let d = p - mean;
        a[0][0] += d.x * d.x;
        a[0][1] += d.x * d.y;
        a[0][2] += d.x * d.z;
        a[1][1] += d.y * d.y;
        a[1][2] += d.y * d.z;
        a[2][2] += d.z * d.z;
    }
    a[1][0] = a[0][1];
    a[2][0] = a[0][2];
    a[2][1] = a[1][2];

    let mut v = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    for _ in 0..24 {
        let pairs = [(0usize, 1usize), (0, 2), (1, 2)];
        let (mut p, mut q) = pairs[0];
        let mut max_off = a[p][q].abs();
        for &(i, j) in &pairs[1..] {
            if a[i][j].abs() > max_off {
                max_off = a[i][j].abs();
                p = i;
                q = j;
            }
        }
        if max_off < 1e-14 {
            break;
        }
        let tau = (a[q][q] - a[p][p]) / (2.0 * a[p][q]);
        let t = if tau >= 0.0 {
            1.0 / (tau + (1.0 + tau * tau).sqrt())
        } else {
            -1.0 / (-tau + (1.0 + tau * tau).sqrt())
        };
        let c = 1.0 / (1.0 + t * t).sqrt();
        let s = t * c;
        let app = a[p][p];
        let aqq = a[q][q];
        let apq = a[p][q];
        a[p][p] = app - t * apq;
        a[q][q] = aqq + t * apq;
        a[p][q] = 0.0;
        a[q][p] = 0.0;
        for r in 0..3 {
            if r != p && r != q {
                let arp = a[r][p];
                let arq = a[r][q];
                a[r][p] = c * arp - s * arq;
                a[p][r] = a[r][p];
                a[r][q] = s * arp + c * arq;
                a[q][r] = a[r][q];
            }
            let vrp = v[r][p];
            let vrq = v[r][q];
            v[r][p] = c * vrp - s * vrq;
            v[r][q] = s * vrp + c * vrq;
        }
    }

    let e0 = Vec3::new(v[0][0], v[1][0], v[2][0]).normalized();
    let e1 = Vec3::new(v[0][1], v[1][1], v[2][1]);
    let e1 = (e1 - e0 * e1.dot(e0)).normalized();
    if e0.len_sq() < 0.5 || e1.len_sq() < 0.5 {
        return default;
    }
    let e2 = e0.cross(e1).normalized();
    [e0, e1, e2]
}

/// Fit a tight oriented bounding box (OBB) using PCA + top face-normal candidate bases.
fn fit_obb_basis_and_bounds(
    pts: &[Vec3],
    candidate_normals: &[(f64, Vec3)],
    min_thickness: f64,
) -> ([Vec3; 3], [f64; 3], [f64; 3], f64) {
    let mut bases: Vec<[Vec3; 3]> = vec![pca_orthonormal_basis(pts), [Vec3::X, Vec3::Y, Vec3::Z]];
    let mut normals = candidate_normals.to_vec();
    normals.sort_by(|a, b| b.0.total_cmp(&a.0));
    for i in 0..normals.len().min(8) {
        let u = normals[i].1.normalized();
        for &(_, n_raw) in normals.iter().take(12).skip(i + 1) {
            let v_raw = n_raw.normalized();
            if u.dot(v_raw).abs() > 0.85 {
                continue;
            }
            let w = u.cross(v_raw).normalized();
            let v = w.cross(u).normalized();
            bases.push([u, v, w]);
            if bases.len() >= 14 {
                break;
            }
        }
        if bases.len() >= 14 {
            break;
        }
    }

    let min_t = min_thickness.max(0.002);
    let mut best_vol = f64::INFINITY;
    let mut best_basis = bases[0];
    let mut best_mn = [0.0f64; 3];
    let mut best_mx = [0.0f64; 3];

    for mut basis in bases {
        if basis[0].cross(basis[1]).dot(basis[2]) < 0.0 {
            basis[2] = -basis[2];
        }
        let mut mn = [f64::INFINITY; 3];
        let mut mx = [f64::NEG_INFINITY; 3];
        for &p in pts {
            for k in 0..3 {
                let d = p.dot(basis[k]);
                mn[k] = mn[k].min(d);
                mx[k] = mx[k].max(d);
            }
        }
        for k in 0..3 {
            if mx[k] - mn[k] < min_t {
                let mid = 0.5 * (mn[k] + mx[k]);
                mn[k] = mid - 0.5 * min_t;
                mx[k] = mid + 0.5 * min_t;
            }
        }
        let vol = (mx[0] - mn[0]) * (mx[1] - mn[1]) * (mx[2] - mn[2]);
        if vol < best_vol {
            best_vol = vol;
            best_basis = basis;
            best_mn = mn;
            best_mx = mx;
        }
    }
    (best_basis, best_mn, best_mx, best_vol)
}

fn fit_obb_cuboid_zup(
    pts: &[Vec3],
    mesh: &PolyMesh,
    comp_faces: &[usize],
    min_thickness: f64,
) -> Option<(Vec<Vec3>, Vec<[usize; 3]>, f64)> {
    if pts.len() < 4 {
        return None;
    }
    let best_normals: Vec<(f64, Vec3)> = comp_faces
        .iter()
        .map(|&fi| (mesh.face_area(fi), mesh.face_normal(fi)))
        .filter(|(a, n)| *a > 1e-10 && n.len_sq() > 0.5)
        .collect();
    let (best_basis, best_mn, best_mx, best_vol) =
        fit_obb_basis_and_bounds(pts, &best_normals, min_thickness);
    let (verts, tris) = make_oriented_cuboid_zup(best_basis, best_mn, best_mx, min_thickness);
    Some((verts, tris, best_vol))
}

fn intersect_3_planes(p0: (Vec3, f64), p1: (Vec3, f64), p2: (Vec3, f64)) -> Option<Vec3> {
    let (n0, b0) = p0;
    let (n1, b1) = p1;
    let (n2, b2) = p2;
    let c12 = n1.cross(n2);
    let det = n0.dot(c12);
    if !det.is_finite() || det.abs() <= 1e-12 {
        return None;
    }
    let x = (c12 * b0 + n2.cross(n0) * b1 + n0.cross(n1) * b2) * (1.0 / det);
    if x.x.is_finite() && x.y.is_finite() && x.z.is_finite() {
        Some(x)
    } else {
        None
    }
}

#[derive(Clone)]
struct BPoly {
    faces: Vec<Vec<Vec3>>,
}

impl BPoly {
    fn from_cuboid(basis: [Vec3; 3], mn: [f64; 3], mx: [f64; 3]) -> Self {
        let c =
            |sx: f64, sy: f64, sz: f64| -> Vec3 { basis[0] * sx + basis[1] * sy + basis[2] * sz };
        let v = [
            c(mn[0], mn[1], mn[2]),
            c(mx[0], mn[1], mn[2]),
            c(mx[0], mx[1], mn[2]),
            c(mn[0], mx[1], mn[2]),
            c(mn[0], mn[1], mx[2]),
            c(mx[0], mn[1], mx[2]),
            c(mx[0], mx[1], mx[2]),
            c(mn[0], mx[1], mx[2]),
        ];
        Self {
            faces: vec![
                vec![v[0], v[3], v[2], v[1]], // -basis[2]
                vec![v[4], v[5], v[6], v[7]], // +basis[2]
                vec![v[0], v[1], v[5], v[4]], // -basis[1]
                vec![v[2], v[3], v[7], v[6]], // +basis[1]
                vec![v[0], v[4], v[7], v[3]], // -basis[0]
                vec![v[1], v[2], v[6], v[5]], // +basis[0]
            ],
        }
    }

    fn orient_face(mut pts: Vec<Vec3>, outward_n: Vec3) -> Vec<Vec3> {
        if pts.len() >= 3 {
            let fn_dir = (pts[1] - pts[0]).cross(pts[2] - pts[0]);
            if fn_dir.dot(outward_n) < 0.0 {
                pts.reverse();
            }
        }
        pts
    }

    fn from_tetrahedron(planes: [(Vec3, f64); 4]) -> Option<Self> {
        let v = [
            intersect_3_planes(planes[1], planes[2], planes[3])?,
            intersect_3_planes(planes[0], planes[2], planes[3])?,
            intersect_3_planes(planes[0], planes[1], planes[3])?,
            intersect_3_planes(planes[0], planes[1], planes[2])?,
        ];
        let faces = vec![
            Self::orient_face(vec![v[1], v[2], v[3]], planes[0].0),
            Self::orient_face(vec![v[0], v[2], v[3]], planes[1].0),
            Self::orient_face(vec![v[0], v[1], v[3]], planes[2].0),
            Self::orient_face(vec![v[0], v[1], v[2]], planes[3].0),
        ];
        Some(Self { faces })
    }

    fn from_prism(sides: [(Vec3, f64); 3], bot: (Vec3, f64), top: (Vec3, f64)) -> Option<Self> {
        let mut b_pts = Vec::with_capacity(3);
        let mut t_pts = Vec::with_capacity(3);
        for i in 0..3 {
            let j = (i + 1) % 3;
            b_pts.push(intersect_3_planes(sides[i], sides[j], bot)?);
            t_pts.push(intersect_3_planes(sides[i], sides[j], top)?);
        }
        let mut faces = vec![
            Self::orient_face(b_pts.clone(), bot.0),
            Self::orient_face(t_pts.clone(), top.0),
        ];
        for i in 0..3 {
            let prev = (i + 2) % 3;
            faces.push(Self::orient_face(
                vec![b_pts[prev], b_pts[i], t_pts[i], t_pts[prev]],
                sides[i].0,
            ));
        }
        Some(Self { faces })
    }

    fn unique_verts(&self, merge_eps: f64) -> Vec<Vec3> {
        let eps2 = merge_eps * merge_eps;
        let mut out: Vec<Vec3> = Vec::new();
        for f in &self.faces {
            for &p in f {
                if !out.iter().any(|&q| (p - q).len_sq() <= eps2) {
                    out.push(p);
                }
            }
        }
        out
    }

    fn volume(&self) -> f64 {
        let Some(origin) = self.faces.first().and_then(|f| f.first()).copied() else {
            return 0.0;
        };
        let mut vol6 = 0.0;
        for f in &self.faces {
            if f.len() < 3 {
                continue;
            }
            let a = f[0] - origin;
            for k in 1..(f.len() - 1) {
                let b = f[k] - origin;
                let c = f[k + 1] - origin;
                vol6 += a.dot(b.cross(c));
            }
        }
        (vol6 / 6.0).abs()
    }

    fn min_edge_len(&self) -> f64 {
        let mut mn = f64::INFINITY;
        for f in &self.faces {
            for i in 0..f.len() {
                let d = (f[(i + 1) % f.len()] - f[i]).len();
                mn = mn.min(d);
            }
        }
        mn
    }

    fn clip(&self, n: Vec3, b: f64, diag: f64) -> Option<Self> {
        let eps = (1e-8 * diag).max(1e-12);
        let pt_eps = (1e-7 * diag).max(1e-11);
        let pt_eps2 = pt_eps * pt_eps;
        let mut max_sd = f64::NEG_INFINITY;
        let mut min_sd = f64::INFINITY;
        for f in &self.faces {
            for &p in f {
                let sd = n.dot(p) - b;
                max_sd = max_sd.max(sd);
                min_sd = min_sd.min(sd);
            }
        }
        if max_sd <= eps || min_sd >= -eps {
            return None;
        }

        let mut new_faces: Vec<Vec<Vec3>> = Vec::with_capacity(self.faces.len() + 1);
        let mut cap_pts: Vec<Vec3> = Vec::new();

        for poly in &self.faces {
            if poly.len() < 3 {
                continue;
            }
            let mut clipped: Vec<Vec3> = Vec::with_capacity(poly.len() + 2);
            for i in 0..poly.len() {
                let a = poly[i];
                let b_pt = poly[(i + 1) % poly.len()];
                let da = n.dot(a) - b;
                let db = n.dot(b_pt) - b;
                if da <= eps {
                    clipped.push(a);
                }
                if da.abs() <= eps {
                    cap_pts.push(a);
                }
                if (da < -eps && db > eps) || (da > eps && db < -eps) {
                    let t = da / (da - db);
                    let hit = a + (b_pt - a) * t;
                    clipped.push(hit);
                    cap_pts.push(hit);
                }
            }
            let mut deduped: Vec<Vec3> = Vec::with_capacity(clipped.len());
            for p in clipped {
                if deduped.last().is_none_or(|&q| (p - q).len_sq() > pt_eps2) {
                    deduped.push(p);
                }
            }
            if deduped.len() >= 2
                && deduped
                    .last()
                    .is_some_and(|last| (deduped[0] - *last).len_sq() <= pt_eps2)
            {
                deduped.pop();
            }
            if deduped.len() >= 3 {
                new_faces.push(deduped);
            }
        }

        let mut unique_cap: Vec<Vec3> = Vec::new();
        for p in cap_pts {
            if !unique_cap.iter().any(|&q| (p - q).len_sq() <= pt_eps2) {
                unique_cap.push(p);
            }
        }
        if unique_cap.len() < 3 {
            return None;
        }
        let mut center = Vec3::ZERO;
        for &p in &unique_cap {
            center += p;
        }
        center = center * (1.0 / unique_cap.len() as f64);
        let ref_v = if n.x.abs() < 0.9 { Vec3::X } else { Vec3::Y };
        let u = ref_v.cross(n).normalized();
        let v = n.cross(u).normalized();
        unique_cap.sort_by(|&a, &b_pt| {
            let da = a - center;
            let db = b_pt - center;
            da.dot(v)
                .atan2(da.dot(u))
                .total_cmp(&db.dot(v).atan2(db.dot(u)))
        });
        let mut cap_area = 0.0;
        for k in 1..(unique_cap.len() - 1) {
            cap_area += (unique_cap[k] - unique_cap[0])
                .cross(unique_cap[k + 1] - unique_cap[0])
                .len();
        }
        if cap_area <= 1e-10 * diag * diag {
            return None;
        }
        new_faces.push(unique_cap);
        if new_faces.len() < 4 {
            return None;
        }
        Some(Self { faces: new_faces })
    }
}

fn finalize_bpoly_hull(
    poly: &BPoly,
    cap: usize,
    merge_eps: f64,
) -> Option<(Vec<Vec3>, Vec<[usize; 3]>)> {
    let verts = poly.unique_verts(merge_eps);
    if verts.len() < 4 || verts.len() > cap {
        return None;
    }
    let (rv, rt) = quickhull_3d(&verts)?;
    if rv.len() <= cap && verify_yup_f32_hull(&rv, &rt) {
        return Some((rv, rt));
    }
    let snapped: Vec<Vec3> = rv
        .iter()
        .map(|&v| {
            Vec3::new(
                canon_f32(v.x as f32) as f64,
                canon_f32(v.y as f32) as f64,
                canon_f32(v.z as f32) as f64,
            )
        })
        .collect();
    if let Some((sv, st)) = quickhull_3d(&snapped) {
        if sv.len() <= cap && verify_yup_f32_hull(&sv, &st) {
            return Some((sv, st));
        }
    }
    None
}

fn build_conservative_bounded_hull(
    pts: &[Vec3],
    hv: &[Vec3],
    ht: &[[usize; 3]],
    cap: usize,
    diag: f64,
    min_thickness: f64,
) -> Option<(Vec<Vec3>, Vec<[usize; 3]>)> {
    let margin = (5e-5 * diag).max(1e-5);
    let merge_eps = (1.5e-5 * diag).max(1e-7);
    let min_edge = 2e-4 * diag;
    let bound_b = |n: Vec3| -> f64 {
        pts.iter()
            .map(|&p| n.dot(p))
            .fold(f64::NEG_INFINITY, f64::max)
            + margin
    };

    let mut face_normals: Vec<(f64, Vec3)> = ht
        .iter()
        .filter_map(|&[a, b, c]| {
            let n = (hv[b] - hv[a]).cross(hv[c] - hv[a]);
            let l = n.len();
            if l > 1e-12 {
                Some((l, n * (1.0 / l)))
            } else {
                None
            }
        })
        .collect();
    face_normals.sort_by(|a, b| b.0.total_cmp(&a.0));

    let (obb_basis, obb_mn, obb_mx, _) =
        fit_obb_basis_and_bounds(pts, &face_normals, min_thickness);

    let mut candidates: Vec<(Vec3, f64)> = Vec::new();
    let mut add_cand = |raw: Vec3| {
        let n = raw.normalized();
        if n.len_sq() < 0.5 {
            return;
        }
        if !candidates.iter().any(|&(pn, _)| pn.dot(n) > 0.996) {
            candidates.push((n, bound_b(n)));
        }
    };
    for &(_, n) in face_normals.iter().take(96) {
        add_cand(n);
    }
    for s0 in [-1.0, 0.0, 1.0] {
        for s1 in [-1.0, 0.0, 1.0] {
            for s2 in [-1.0, 0.0, 1.0] {
                if s0 != 0.0 || s1 != 0.0 || s2 != 0.0 {
                    add_cand(obb_basis[0] * s0 + obb_basis[1] * s1 + obb_basis[2] * s2);
                }
            }
        }
    }

    let mut cur: Option<BPoly> = None;
    let mut cur_vol = f64::INFINITY;

    if cap >= 8 {
        let mn = [obb_mn[0] - margin, obb_mn[1] - margin, obb_mn[2] - margin];
        let mx = [obb_mx[0] + margin, obb_mx[1] + margin, obb_mx[2] + margin];
        let obb = BPoly::from_cuboid(obb_basis, mn, mx);
        cur_vol = obb.volume();
        cur = Some(obb);
    } else {
        // Build tight bounding tetrahedron (4 verts) or triangular prism (6 verts for cap >= 6)
        let mut ext_h = [0.0f64; 3];
        for k in 0..3 {
            ext_h[k] = (0.5 * (obb_mx[k] - obb_mn[k])).max(1e-4);
        }
        for sign in [1.0, -1.0] {
            let dirs = [
                [sign, sign, sign],
                [sign, -sign, -sign],
                [-sign, sign, -sign],
                [-sign, -sign, sign],
            ];
            let mut planes = [(Vec3::X, 0.0); 4];
            for (i, d) in dirs.iter().enumerate() {
                let n = (obb_basis[0] * (d[0] / ext_h[0])
                    + obb_basis[1] * (d[1] / ext_h[1])
                    + obb_basis[2] * (d[2] / ext_h[2]))
                    .normalized();
                planes[i] = (n, bound_b(n));
            }
            if let Some(tet) = BPoly::from_tetrahedron(planes) {
                let v = tet.volume();
                if v < cur_vol && finalize_bpoly_hull(&tet, cap, merge_eps).is_some() {
                    cur_vol = v;
                    cur = Some(tet);
                }
            }
        }
        if cap >= 6 {
            for ax in 0..3 {
                let w = obb_basis[ax];
                let u = obb_basis[(ax + 1) % 3];
                let v = obb_basis[(ax + 2) % 3];
                let bot = (-w, bound_b(-w));
                let top = (w, bound_b(w));
                for phase in [0.0f64, std::f64::consts::FRAC_PI_6] {
                    let mut sides = [(Vec3::X, 0.0); 3];
                    for (k, slot) in sides.iter_mut().enumerate() {
                        let ang = phase + (k as f64) * 2.0 * std::f64::consts::FRAC_PI_3;
                        let n = (u * ang.cos() + v * ang.sin()).normalized();
                        *slot = (n, bound_b(n));
                    }
                    if let Some(prism) = BPoly::from_prism(sides, bot, top) {
                        let pv = prism.volume();
                        if pv < cur_vol && finalize_bpoly_hull(&prism, cap, merge_eps).is_some() {
                            cur_vol = pv;
                            cur = Some(prism);
                        }
                    }
                }
            }
        }
    }

    let mut poly = cur?;
    let mut best_final = finalize_bpoly_hull(&poly, cap, merge_eps)?;

    for _ in 0..cap {
        let cur_verts = poly.unique_verts(merge_eps);
        if cur_verts.len() >= cap {
            break;
        }
        let mut ranked: Vec<(f64, usize)> = candidates
            .iter()
            .enumerate()
            .filter_map(|(ci, &(n, b))| {
                let prot = cur_verts
                    .iter()
                    .map(|&v| n.dot(v) - b)
                    .fold(0.0f64, f64::max);
                (prot > min_edge).then_some((prot, ci))
            })
            .collect();
        ranked.sort_by(|a, b| b.0.total_cmp(&a.0));

        let mut scored_steps: Vec<(f64, BPoly)> = Vec::new();
        for &(_, ci) in ranked.iter().take(24) {
            let (n, b) = candidates[ci];
            let Some(next) = poly.clip(n, b, diag) else {
                continue;
            };
            if next.min_edge_len() < min_edge {
                continue;
            }
            let nv = next.unique_verts(merge_eps);
            if nv.len() < 4 || nv.len() > cap {
                continue;
            }
            let next_vol = next.volume();
            let vol_saved = cur_vol - next_vol;
            if vol_saved <= 1e-6 * cur_vol {
                continue;
            }
            let dv = (nv.len() as isize - cur_verts.len() as isize).max(1) as f64;
            scored_steps.push((vol_saved / dv, next));
        }
        scored_steps.sort_by(|a, b| b.0.total_cmp(&a.0));
        let mut accepted = None;
        for (_, next_poly) in scored_steps {
            if let Some(finalized) = finalize_bpoly_hull(&next_poly, cap, merge_eps) {
                accepted = Some((next_poly, finalized));
                break;
            }
        }
        let Some((next_poly, next_final)) = accepted else {
            break;
        };
        cur_vol = next_poly.volume();
        poly = next_poly;
        best_final = next_final;
    }

    Some(best_final)
}

pub(crate) fn build_capped_quickhull(
    pts: &[Vec3],
    cfg: &CollisionConfig,
) -> Option<(Vec<Vec3>, Vec<[usize; 3]>, f64)> {
    if cfg.max_hull_verts < 4 {
        return None;
    }
    let cap = cfg.max_hull_verts;
    let padded = enforce_min_thickness_zup(pts, cfg.min_thickness_m);
    let (mut hv, mut ht) = quickhull_3d(&padded)?;
    let uncapped_vol = if padded.len() == pts.len() {
        signed_mesh_volume(&hv, &ht).max(1e-11)
    } else {
        quickhull_3d(pts)
            .map(|(uv, ut)| signed_mesh_volume(&uv, &ut))
            .unwrap_or_else(|| signed_mesh_volume(&hv, &ht))
            .max(1e-11)
    };

    if hv.len() > cap {
        let (mn, mx) = aabb_vec3(&padded);
        let diag = (mx - mn).len().max(1e-4);
        let (bv, bt) =
            build_conservative_bounded_hull(&padded, &hv, &ht, cap, diag, cfg.min_thickness_m)?;
        hv = bv;
        ht = bt;
    } else if !verify_yup_f32_hull(&hv, &ht) {
        let snapped: Vec<Vec3> = hv
            .iter()
            .map(|&v| {
                Vec3::new(
                    canon_f32(v.x as f32) as f64,
                    canon_f32(v.y as f32) as f64,
                    canon_f32(v.z as f32) as f64,
                )
            })
            .collect();
        if let Some((sv, st)) = quickhull_3d(&snapped) {
            if sv.len() <= cap && verify_yup_f32_hull(&sv, &st) {
                hv = sv;
                ht = st;
            }
        }
    }

    if hv.len() > cap
        || verify_closed_outward_convex_hull_zup(&hv, &ht).is_err()
        || !verify_yup_f32_hull(&hv, &ht)
    {
        return None;
    }
    Some((hv, ht, uncapped_vol))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum EffectiveMode {
    Box,
    Hull,
    AutoSingle,
    AutoDecomp,
    Decomp,
}

struct ComponentData {
    comp_order: usize,
    tris_pts: Vec<[Vec3; 3]>,
    pts_m: Vec<Vec3>,
    comp_faces: Vec<usize>,
    mn: Vec3,
    mx: Vec3,
    mesh_vol: f64,
    box_vol: f64,
}

fn collect_components(mesh: &PolyMesh, scale: f64) -> Vec<ComponentData> {
    let mut vert_faces: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    for (fi, f) in mesh.faces.iter().enumerate() {
        for &vi in &f.verts {
            vert_faces.entry(vi).or_default().push(fi);
        }
    }

    let mut visited_face = vec![false; mesh.faces.len()];
    let mut raw_components: Vec<([i64; 3], usize, Vec<usize>)> = Vec::new();
    for start_fi in 0..mesh.faces.len() {
        if visited_face[start_fi] {
            continue;
        }
        let mut comp_faces = Vec::new();
        let mut q = VecDeque::new();
        visited_face[start_fi] = true;
        q.push_back(start_fi);
        let mut mn = Vec3::new(f64::INFINITY, f64::INFINITY, f64::INFINITY);
        while let Some(fi) = q.pop_front() {
            comp_faces.push(fi);
            for &vi in &mesh.faces[fi].verts {
                let v = mesh.verts[vi];
                mn.x = mn.x.min(v.x);
                mn.y = mn.y.min(v.y);
                mn.z = mn.z.min(v.z);
                if let Some(nbrs) = vert_faces.get(&vi) {
                    for &nfi in nbrs {
                        if !visited_face[nfi] {
                            visited_face[nfi] = true;
                            q.push_back(nfi);
                        }
                    }
                }
            }
        }
        let qmin = [
            (mn.x * 1e5).round() as i64,
            (mn.y * 1e5).round() as i64,
            (mn.z * 1e5).round() as i64,
        ];
        raw_components.push((qmin, start_fi, comp_faces));
    }
    raw_components.sort_by(|a, b| a.0.cmp(&b.0).then(a.1.cmp(&b.1)));

    let mesh_verts_m: Vec<Vec3> = mesh.verts.iter().map(|&v| v * scale).collect();
    raw_components
        .into_iter()
        .enumerate()
        .map(|(comp_order, (_, _, comp_faces))| {
            let mut comp_tris = Vec::new();
            let mut tris_pts = Vec::new();
            let mut comp_vert_set = BTreeSet::new();
            let mut mn = Vec3::new(f64::INFINITY, f64::INFINITY, f64::INFINITY);
            let mut mx = Vec3::new(f64::NEG_INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY);
            for &fi in &comp_faces {
                for &vi in &mesh.faces[fi].verts {
                    comp_vert_set.insert(vi);
                    let v = mesh_verts_m[vi];
                    mn.x = mn.x.min(v.x);
                    mn.y = mn.y.min(v.y);
                    mn.z = mn.z.min(v.z);
                    mx.x = mx.x.max(v.x);
                    mx.y = mx.y.max(v.y);
                    mx.z = mx.z.max(v.z);
                }
                for corners in triangulate_corners_safe(mesh, fi) {
                    let tri = corners.map(|corner| mesh.faces[fi].verts[corner]);
                    comp_tris.push(tri);
                    tris_pts.push([
                        mesh_verts_m[tri[0]],
                        mesh_verts_m[tri[1]],
                        mesh_verts_m[tri[2]],
                    ]);
                }
            }
            let pts_m: Vec<Vec3> = comp_vert_set.iter().map(|&vi| mesh_verts_m[vi]).collect();
            let mesh_vol = signed_mesh_volume(&mesh_verts_m, &comp_tris);
            let box_vol =
                ((mx.x - mn.x).max(1e-4)) * ((mx.y - mn.y).max(1e-4)) * ((mx.z - mn.z).max(1e-4));
            ComponentData {
                comp_order,
                tris_pts,
                pts_m,
                comp_faces,
                mn,
                mx,
                mesh_vol,
                box_vol,
            }
        })
        .collect()
}

fn single_hull_for_component(
    comp: &ComponentData,
    mesh: &PolyMesh,
    cfg: &CollisionConfig,
    diags: &mut Vec<Diagnostic>,
) -> Result<(HullEntry, f64), String> {
    if let Some((hv, ht, uncapped_vol)) = build_capped_quickhull(&comp.pts_m, cfg) {
        let conc = ((uncapped_vol - comp.mesh_vol) / uncapped_vol.max(1e-11)).clamp(0.0, 1.0);
        return Ok(((hv, ht, conc), uncapped_vol));
    }
    if cfg.max_hull_verts >= 8 {
        if let Some((ov, ot, obb_vol)) =
            fit_obb_cuboid_zup(&comp.pts_m, mesh, &comp.comp_faces, cfg.min_thickness_m)
        {
            let uv = obb_vol.max(1e-11);
            let conc = ((uv - comp.mesh_vol) / uv).clamp(0.0, 1.0);
            diags.push(Diagnostic {
                level: DiagLevel::Warn,
                code: "COLLIDER_AABB_FALLBACK".into(),
                message: format!(
                    "QuickHull failed for component {}; falling back to OBB collider",
                    comp.comp_order
                ),
            });
            return Ok(((ov, ot, conc), uv));
        }
        let (bv, bt) = make_aabb_cuboid_zup(comp.mn, comp.mx, cfg.min_thickness_m);
        let uv = comp.box_vol.max(1e-11);
        let conc = ((uv - comp.mesh_vol) / uv).clamp(0.0, 1.0);
        diags.push(Diagnostic {
            level: DiagLevel::Warn,
            code: "COLLIDER_AABB_FALLBACK".into(),
            message: format!(
                "QuickHull failed for component {}; falling back to AABB collider",
                comp.comp_order
            ),
        });
        return Ok(((bv, bt, conc), uv));
    }
    Err(format!(
        "component {} could not build a closed convex hull within max_hull_verts={} without dropping coverage",
        comp.comp_order, cfg.max_hull_verts
    ))
}

/// Partition `mesh` into deterministic connected components and build `UBX_` or `UCX_` colliders
/// in meters, Y-up RH, strictly honoring `mode`, global `cfg.max_hulls`, and `cfg.max_hull_verts`.
///
/// Returns `Err` whenever honoring `max_hulls` or `max_hull_verts` would drop collision coverage.
pub fn build_colliders_with_mode(
    mesh: &PolyMesh,
    asset_name: &str,
    unit: Unit,
    cfg: &CollisionConfig,
    mode: CollisionMode,
    diags: &mut Vec<Diagnostic>,
) -> Result<Vec<CompiledCollider>, String> {
    if !cfg.enabled || mode == CollisionMode::None || mesh.faces.is_empty() || mesh.verts.is_empty()
    {
        return Ok(Vec::new());
    }

    let effective = match mode {
        CollisionMode::None => return Ok(Vec::new()),
        CollisionMode::Box => EffectiveMode::Box,
        CollisionMode::Hull => EffectiveMode::Hull,
        CollisionMode::Decomp => EffectiveMode::Decomp,
        CollisionMode::Auto => {
            if cfg.decompose {
                EffectiveMode::AutoDecomp
            } else {
                EffectiveMode::AutoSingle
            }
        }
    };

    if cfg.max_hulls == 0 {
        return Err(
            "collision max_hulls is 0; honoring budget would drop all collision coverage".into(),
        );
    }
    if effective != EffectiveMode::Box && cfg.max_hull_verts < 4 {
        return Err(format!(
            "collision max_hull_verts ({}) must be >= 4 for closed 3D convex hulls",
            cfg.max_hull_verts
        ));
    }

    let scale = unit.meters_per_unit();
    let components = collect_components(mesh, scale);
    if components.is_empty() {
        return Ok(Vec::new());
    }
    if components.len() > cfg.max_hulls {
        return Err(format!(
            "mesh has {} disconnected components exceeding global max_hulls={}; honoring budget would drop collision coverage",
            components.len(),
            cfg.max_hulls
        ));
    }

    let mut per_comp_results: Vec<Vec<(ColliderKind, HullEntry)>> =
        vec![Vec::new(); components.len()];
    let mut decomp_inputs: Vec<DecompInput> = Vec::new();

    for comp in &components {
        match effective {
            EffectiveMode::Box => {
                let (bv, bt) = make_aabb_cuboid_zup(comp.mn, comp.mx, cfg.min_thickness_m);
                let conc =
                    ((comp.box_vol - comp.mesh_vol) / comp.box_vol.max(1e-11)).clamp(0.0, 1.0);
                per_comp_results[comp.comp_order].push((ColliderKind::BoxUbx, (bv, bt, conc)));
            }
            EffectiveMode::Hull => {
                let (hull, _) = single_hull_for_component(comp, mesh, cfg, diags)?;
                per_comp_results[comp.comp_order].push((ColliderKind::ConvexUcx, hull));
            }
            EffectiveMode::AutoSingle | EffectiveMode::AutoDecomp => {
                if comp.box_vol > 1e-10
                    && (comp.mesh_vol / comp.box_vol) >= cfg.prefer_ubx_threshold
                {
                    let (bv, bt) = make_aabb_cuboid_zup(comp.mn, comp.mx, cfg.min_thickness_m);
                    let conc = ((comp.box_vol - comp.mesh_vol) / comp.box_vol).clamp(0.0, 1.0);
                    per_comp_results[comp.comp_order].push((ColliderKind::BoxUbx, (bv, bt, conc)));
                    continue;
                }
                if cfg.max_hull_verts >= 8 {
                    if let Some((ov, ot, obb_vol)) =
                        fit_obb_cuboid_zup(&comp.pts_m, mesh, &comp.comp_faces, cfg.min_thickness_m)
                    {
                        if obb_vol > 1e-10 && (comp.mesh_vol / obb_vol) >= cfg.prefer_ubx_threshold
                        {
                            let conc = ((obb_vol - comp.mesh_vol) / obb_vol).clamp(0.0, 1.0);
                            per_comp_results[comp.comp_order]
                                .push((ColliderKind::ConvexUcx, (ov, ot, conc)));
                            continue;
                        }
                    }
                }
                let (base_hull, uncapped_hull_vol) =
                    single_hull_for_component(comp, mesh, cfg, diags)?;
                if effective == EffectiveMode::AutoDecomp
                    && comp.tris_pts.len() >= 4
                    && tri_soup_volume_zup(&comp.tris_pts) > 1e-11
                {
                    decomp_inputs.push(DecompInput {
                        comp_order: comp.comp_order,
                        tris: comp.tris_pts.clone(),
                        mesh_vol: comp.mesh_vol,
                        base_hull,
                        uncapped_hull_vol,
                    });
                } else {
                    per_comp_results[comp.comp_order].push((ColliderKind::ConvexUcx, base_hull));
                }
            }
            EffectiveMode::Decomp => {
                let (base_hull, uncapped_hull_vol) =
                    single_hull_for_component(comp, mesh, cfg, diags)?;
                if comp.tris_pts.len() >= 4 && tri_soup_volume_zup(&comp.tris_pts) > 1e-11 {
                    decomp_inputs.push(DecompInput {
                        comp_order: comp.comp_order,
                        tris: comp.tris_pts.clone(),
                        mesh_vol: comp.mesh_vol,
                        base_hull,
                        uncapped_hull_vol,
                    });
                } else {
                    per_comp_results[comp.comp_order].push((ColliderKind::ConvexUcx, base_hull));
                }
            }
        }
    }

    if !decomp_inputs.is_empty() {
        let fixed_count: usize = per_comp_results.iter().map(|v| v.len()).sum();
        let remaining_budget = cfg.max_hulls.saturating_sub(fixed_count);
        let (decomposed, summary) =
            decompose_components_within_budget(decomp_inputs, cfg, remaining_budget)?;
        for (comp_order, hull) in decomposed {
            per_comp_results[comp_order].push((ColliderKind::ConvexUcx, hull));
        }
        diags.push(Diagnostic {
            level: DiagLevel::Info,
            code: "COLLISION_DECOMP_SUMMARY".into(),
            message: format!(
                "{}: {} components -> {} UCX hulls (max_concavity={:.1}%, C_vol={:.4}m)",
                summary.algorithm,
                summary.input_components,
                summary.output_hulls,
                summary.max_concavity * 100.0,
                summary.max_vhacd_concavity_m
            ),
        });
    }

    let mut colliders = Vec::new();
    for comp_hulls in per_comp_results {
        if comp_hulls.is_empty() {
            return Err("internal collision error: component ended with zero colliders".into());
        }
        for (kind, hull) in comp_hulls {
            colliders.push(compile_collider(
                kind,
                hull,
                asset_name,
                colliders.len(),
                cfg,
                diags,
            )?);
        }
    }
    if colliders.len() > cfg.max_hulls {
        return Err(format!(
            "collision output {} exceeded global max_hulls={}",
            colliders.len(),
            cfg.max_hulls
        ));
    }
    Ok(colliders)
}

/// Partition `mesh` into deterministic connected components and build `UBX_` or `UCX_` colliders
/// in meters, Y-up RH, reading `cfg.mode` (and legacy `cfg.enabled` / `cfg.decompose` flags).
pub fn build_colliders(
    mesh: &PolyMesh,
    asset_name: &str,
    unit: Unit,
    cfg: &CollisionConfig,
    diags: &mut Vec<Diagnostic>,
) -> Result<Vec<CompiledCollider>, String> {
    build_colliders_with_mode(mesh, asset_name, unit, cfg, cfg.mode, diags)
}

fn compile_collider(
    kind: ColliderKind,
    (verts_zup, tris, concavity): HullEntry,
    asset_name: &str,
    hull_idx: usize,
    cfg: &CollisionConfig,
    diags: &mut Vec<Diagnostic>,
) -> Result<CompiledCollider, String> {
    let prefix = match kind {
        ColliderKind::BoxUbx => "UBX",
        ColliderKind::ConvexUcx => "UCX",
    };
    let cname = format!("{prefix}_{asset_name}_{hull_idx:02}");

    if concavity > cfg.concavity_warn {
        diags.push(Diagnostic {
            level: DiagLevel::Warn,
            code: "COLLISION_CONCAVE".into(),
            message: format!(
                "{cname} concavity is {:.1}% (pass --decompose to split into multiple convex hulls)",
                concavity * 100.0
            ),
        });
    }

    let positions: Vec<[f32; 3]> = verts_zup
        .iter()
        .map(|&v| zup_to_yup_pos(v, 1.0))
        .map(|p| [canon_f32(p[0]), canon_f32(p[1]), canon_f32(p[2])])
        .collect();
    let mut indices = Vec::with_capacity(tris.len() * 3);
    for &[a, b, c] in &tris {
        indices.push(a as u32);
        indices.push(b as u32);
        indices.push(c as u32);
    }

    let compiled = CompiledCollider {
        name: cname,
        kind,
        positions,
        indices,
        concavity,
    };
    verify_compiled_collider(&compiled)?;
    Ok(compiled)
}
