//! Tier 2 concave convex decomposition: voxel-guided triangle BSP (V-HACD-style).
//!
//! Algorithm:
//!   1. Conservative surface + Z-parity solid voxelization of the closed triangle soup on a
//!      bounded deterministic grid (<= 24 cells per axis).
//!   2. Voxel profile analysis along world (X/Y/Z) and PCA axes to discover split planes at
//!      cross-sectional step transitions (e.g. L-bracket corners, doorway lintels) and hollow
//!      void maxima (e.g. arches, U-channels, pipes), plus quartile/midplane candidates.
//!   3. Fast V-HACD-style voxel hull-excess + balance scoring to shortlist top planes, followed by
//!      exact Sutherland-Hodgman closed triangle-soup plane clipping (with 2D loop chaining and
//!      Eberly hole-bridging ear-clipping caps) and global best-first splitting within `max_hulls`.

use super::{
    build_capped_quickhull, pca_orthonormal_basis, quickhull_3d, signed_mesh_volume,
    verify_closed_outward_convex_hull_zup, HullEntry,
};
use crate::CollisionConfig;
use forma_core::math::Vec3;
use std::collections::BTreeMap;
use std::f64::consts::PI;

const VOXEL_TARGET_RES: usize = 20;
const VOXEL_MAX_AXIS: usize = 24;
const MAX_DECOMP_DEPTH: usize = 5;

#[derive(Debug, Clone)]
pub(crate) struct DecompInput {
    pub comp_order: usize,
    pub tris: Vec<[Vec3; 3]>,
    pub mesh_vol: f64,
    pub base_hull: HullEntry,
    pub uncapped_hull_vol: f64,
}

#[derive(Debug, Clone)]
struct DecompPiece {
    comp_order: usize,
    tris: Vec<[Vec3; 3]>,
    hull_verts: Vec<Vec3>,
    hull_tris: Vec<[usize; 3]>,
    uncapped_hull_vol: f64,
    mesh_vol: f64,
    concavity: f64,
    vhacd_concavity: f64,
    depth: usize,
    unsplit_tried: bool,
}

#[derive(Debug, Clone)]
pub(crate) struct DecompSummary {
    pub algorithm: &'static str,
    pub input_components: usize,
    pub output_hulls: usize,
    pub max_concavity: f64,
    pub max_vhacd_concavity_m: f64,
}

#[inline]
pub(crate) fn vhacd_equivalent_radius(hull_vol: f64, mesh_vol: f64) -> f64 {
    let deficit = (hull_vol - mesh_vol).max(0.0);
    (3.0 * deficit / (4.0 * PI)).cbrt()
}

pub(crate) fn tri_soup_volume_zup(tris: &[[Vec3; 3]]) -> f64 {
    if tris.is_empty() {
        return 0.0;
    }
    let origin = tris[0][0];
    let mut v6 = 0.0;
    for t in tris {
        let a = t[0] - origin;
        let b = t[1] - origin;
        let c = t[2] - origin;
        v6 += a.dot(b.cross(c));
    }
    (v6 / 6.0).abs()
}

fn poly_signed_area_2d(proj: &[[f64; 2]]) -> f64 {
    let n = proj.len();
    let mut area2 = 0.0;
    for i in 0..n {
        let j = (i + 1) % n;
        area2 += proj[i][0] * proj[j][1] - proj[j][0] * proj[i][1];
    }
    area2
}

fn point_in_poly_2d(p: [f64; 2], poly: &[[f64; 2]]) -> bool {
    let mut inside = false;
    let n = poly.len();
    for i in 0..n {
        let a = poly[i];
        let b = poly[(i + 1) % n];
        if (a[1] > p[1]) != (b[1] > p[1]) {
            let x_hit = a[0] + (p[1] - a[1]) * (b[0] - a[0]) / (b[1] - a[1]);
            if p[0] < x_hit {
                inside = !inside;
            }
        }
    }
    inside
}

fn orient_2d(a: [f64; 2], b: [f64; 2], c: [f64; 2]) -> f64 {
    (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
}

fn same_pt_2d(a: [f64; 2], b: [f64; 2]) -> bool {
    (a[0] - b[0]).abs() < 1e-9 && (a[1] - b[1]).abs() < 1e-9
}

fn ear_clip_bridged_loop(pts_3d: &[Vec3], proj: &[[f64; 2]]) -> Vec<[Vec3; 3]> {
    let n = pts_3d.len();
    if n < 3 {
        return Vec::new();
    }
    let point_in = |p: usize, a: usize, b: usize, c: usize| -> bool {
        let s0 = orient_2d(proj[a], proj[b], proj[p]);
        let s1 = orient_2d(proj[b], proj[c], proj[p]);
        let s2 = orient_2d(proj[c], proj[a], proj[p]);
        s0 >= -1e-12 && s1 >= -1e-12 && s2 >= -1e-12
    };

    let mut poly: Vec<usize> = (0..n).collect();
    let mut tris_idx: Vec<[usize; 3]> = Vec::with_capacity(n.saturating_sub(2));
    let mut guard = n * n + 16;
    while poly.len() > 3 && guard > 0 {
        guard -= 1;
        let m = poly.len();
        let mut clipped = false;
        for tol in [1e-12, -1e-12] {
            for i in 0..m {
                let prev = poly[(i + m - 1) % m];
                let curr = poly[i];
                let next = poly[(i + 1) % m];
                let cr = orient_2d(proj[prev], proj[curr], proj[next]);
                if cr <= tol {
                    continue;
                }
                let any_inside = poly.iter().copied().any(|vj| {
                    vj != prev
                        && vj != curr
                        && vj != next
                        && !same_pt_2d(proj[vj], proj[prev])
                        && !same_pt_2d(proj[vj], proj[curr])
                        && !same_pt_2d(proj[vj], proj[next])
                        && cr > 1e-12
                        && point_in(vj, prev, curr, next)
                });
                if !any_inside {
                    if cr > 1e-12 {
                        tris_idx.push([prev, curr, next]);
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
            for k in 1..(poly.len() - 1) {
                tris_idx.push([poly[0], poly[k], poly[k + 1]]);
            }
            poly.clear();
            break;
        }
    }
    if poly.len() == 3 && orient_2d(proj[poly[0]], proj[poly[1]], proj[poly[2]]) > 1e-12 {
        tris_idx.push([poly[0], poly[1], poly[2]]);
    }

    tris_idx
        .into_iter()
        .map(|[a, b, c]| [pts_3d[a], pts_3d[b], pts_3d[c]])
        .collect()
}

/// Bridge CW inner holes into their enclosing CCW outer loop (Eberly algorithm) and ear-clip.
fn triangulate_outer_with_holes(
    outer_3d: &[Vec3],
    outer_2d: &[[f64; 2]],
    mut holes: Vec<(Vec<Vec3>, Vec<[f64; 2]>)>,
) -> Vec<[Vec3; 3]> {
    if holes.is_empty() {
        return ear_clip_bridged_loop(outer_3d, outer_2d);
    }
    holes.sort_by(|a, b| {
        let max_ax = a.1.iter().map(|p| p[0]).fold(f64::NEG_INFINITY, f64::max);
        let max_bx = b.1.iter().map(|p| p[0]).fold(f64::NEG_INFINITY, f64::max);
        max_bx.total_cmp(&max_ax)
    });

    let mut poly_3d = outer_3d.to_vec();
    let mut poly_2d = outer_2d.to_vec();

    for (h3d, h2d) in holes {
        if h2d.len() < 3 {
            continue;
        }
        let mut m_idx = 0usize;
        for (i, &p) in h2d.iter().enumerate() {
            if p[0] > h2d[m_idx][0] || (p[0] == h2d[m_idx][0] && p[1] > h2d[m_idx][1]) {
                m_idx = i;
            }
        }
        let m_pt = h2d[m_idx];
        let n = poly_2d.len();
        let mut best_x = f64::INFINITY;
        let mut best_edge = None;
        for i in 0..n {
            let a = poly_2d[i];
            let b = poly_2d[(i + 1) % n];
            // Outer loop is CCW, so +X ray exits interior only through upward edges (half-open)
            if a[1] <= m_pt[1] && b[1] > m_pt[1] {
                let x_hit = a[0] + (m_pt[1] - a[1]) * (b[0] - a[0]) / (b[1] - a[1]);
                if x_hit >= m_pt[0] - 1e-10 && x_hit < best_x {
                    best_x = x_hit;
                    best_edge = Some(i);
                }
            }
        }
        let Some(ei) = best_edge else {
            continue;
        };
        let i_pt = [best_x, m_pt[1]];
        let e1 = ei;
        let e2 = (ei + 1) % n;
        let mut p_idx = if poly_2d[e1][0] >= poly_2d[e2][0] {
            e1
        } else {
            e2
        };
        let p_pt = poly_2d[p_idx];

        // Check if any reflex vertex inside triangle (m_pt, i_pt, p_pt) blocks direct visibility
        let mut best_ang = f64::INFINITY;
        let mut best_dist = f64::INFINITY;
        for r in 0..n {
            if r == p_idx {
                continue;
            }
            let rp = poly_2d[r];
            if rp[0] < m_pt[0] - 1e-10 || same_pt_2d(rp, p_pt) {
                continue;
            }
            let prev = poly_2d[(r + n - 1) % n];
            let next = poly_2d[(r + 1) % n];
            if orient_2d(prev, rp, next) >= -1e-12 {
                continue;
            }
            let s0 = orient_2d(m_pt, i_pt, rp);
            let s1 = orient_2d(i_pt, p_pt, rp);
            let s2 = orient_2d(p_pt, m_pt, rp);
            let inside = (s0 >= -1e-12 && s1 >= -1e-12 && s2 >= -1e-12)
                || (s0 <= 1e-12 && s1 <= 1e-12 && s2 <= 1e-12);
            if inside {
                let dx = rp[0] - m_pt[0];
                let dy = (rp[1] - m_pt[1]).abs();
                let ang = dy.atan2(dx.max(1e-12));
                let d2 = dx * dx + dy * dy;
                if ang < best_ang - 1e-12 || ((ang - best_ang).abs() <= 1e-12 && d2 < best_dist) {
                    best_ang = ang;
                    best_dist = d2;
                    p_idx = r;
                }
            }
        }

        // Splice hole CW into outer CCW right after p_idx
        let hn = h2d.len();
        let mut next_3d = Vec::with_capacity(poly_3d.len() + hn + 2);
        let mut next_2d = Vec::with_capacity(poly_2d.len() + hn + 2);
        next_3d.extend_from_slice(&poly_3d[..=p_idx]);
        next_2d.extend_from_slice(&poly_2d[..=p_idx]);
        for k in 0..=hn {
            let hi = (m_idx + k) % hn;
            next_3d.push(h3d[hi]);
            next_2d.push(h2d[hi]);
        }
        next_3d.push(poly_3d[p_idx]);
        next_2d.push(poly_2d[p_idx]);
        next_3d.extend_from_slice(&poly_3d[p_idx + 1..]);
        next_2d.extend_from_slice(&poly_2d[p_idx + 1..]);
        poly_3d = next_3d;
        poly_2d = next_2d;
    }

    ear_clip_bridged_loop(&poly_3d, &poly_2d)
}

/// Split a closed triangle soup by plane `plane_n · x + plane_d = 0`, chaining boundary cut
/// edges into closed 2D loops and ear-clipping each simple loop so hollow/multi-loop meshes
/// preserve exact volume and watertight hull points.
pub(crate) fn split_tri_soup_by_plane(
    tris: &[[Vec3; 3]],
    plane_n: Vec3,
    plane_d: f64,
) -> (Vec<[Vec3; 3]>, Vec<[Vec3; 3]>) {
    let eps = 1e-6;
    let mut neg = Vec::new();
    let mut pos = Vec::new();

    for &tri in tris {
        let sd = [
            plane_n.dot(tri[0]) + plane_d,
            plane_n.dot(tri[1]) + plane_d,
            plane_n.dot(tri[2]) + plane_d,
        ];
        let all_neg = sd[0] <= eps && sd[1] <= eps && sd[2] <= eps;
        let all_pos = sd[0] >= -eps && sd[1] >= -eps && sd[2] >= -eps;
        if all_neg && !all_pos {
            neg.push(tri);
            continue;
        }
        if all_pos && !all_neg {
            pos.push(tri);
            continue;
        }
        if all_neg && all_pos {
            let tn = (tri[1] - tri[0]).cross(tri[2] - tri[0]);
            if tn.dot(plane_n) >= 0.0 {
                neg.push(tri);
            } else {
                pos.push(tri);
            }
            continue;
        }

        let mut poly_neg: Vec<Vec3> = Vec::with_capacity(4);
        let mut poly_pos: Vec<Vec3> = Vec::with_capacity(4);
        for i in 0..3 {
            let j = (i + 1) % 3;
            let a = tri[i];
            let b = tri[j];
            let da = sd[i];
            let db = sd[j];
            if da <= eps {
                poly_neg.push(a);
            }
            if da >= -eps {
                poly_pos.push(a);
            }
            if (da < -eps && db > eps) || (da > eps && db < -eps) {
                let t = da / (da - db);
                let hit = a + (b - a) * t;
                poly_neg.push(hit);
                poly_pos.push(hit);
            }
        }
        if poly_neg.len() >= 3 {
            for k in 1..(poly_neg.len() - 1) {
                neg.push([poly_neg[0], poly_neg[k], poly_neg[k + 1]]);
            }
        }
        if poly_pos.len() >= 3 {
            for k in 1..(poly_pos.len() - 1) {
                pos.push([poly_pos[0], poly_pos[k], poly_pos[k + 1]]);
            }
        }
    }

    let ref_v = if plane_n.x.abs() < 0.9 {
        Vec3::X
    } else {
        Vec3::Y
    };
    let u_axis = ref_v.cross(plane_n).normalized();
    let v_axis = plane_n.cross(u_axis).normalized();
    let project_to_plane = |p: Vec3| -> Vec3 { p - plane_n * (plane_n.dot(p) + plane_d) };
    let key2d = |p: Vec3| -> [i64; 2] {
        [
            (p.dot(u_axis) * 1e5).round() as i64,
            (p.dot(v_axis) * 1e5).round() as i64,
        ]
    };

    let mut half_edges: BTreeMap<([i64; 2], [i64; 2]), usize> = BTreeMap::new();
    let mut key_pts: BTreeMap<[i64; 2], Vec3> = BTreeMap::new();
    for tri in &neg {
        let sd = [
            plane_n.dot(tri[0]) + plane_d,
            plane_n.dot(tri[1]) + plane_d,
            plane_n.dot(tri[2]) + plane_d,
        ];
        for i in 0..3 {
            let j = (i + 1) % 3;
            if sd[i].abs() <= eps && sd[j].abs() <= eps {
                let pa = project_to_plane(tri[i]);
                let pb = project_to_plane(tri[j]);
                let ka = key2d(pa);
                let kb = key2d(pb);
                if ka == kb {
                    continue;
                }
                key_pts.entry(ka).or_insert(pa);
                key_pts.entry(kb).or_insert(pb);
                if let Some(cnt) = half_edges.get_mut(&(kb, ka)) {
                    if *cnt > 1 {
                        *cnt -= 1;
                    } else {
                        half_edges.remove(&(kb, ka));
                    }
                } else {
                    *half_edges.entry((ka, kb)).or_insert(0) += 1;
                }
            }
        }
    }

    let mut adj: BTreeMap<[i64; 2], Vec<[i64; 2]>> = BTreeMap::new();
    for ((ka, kb), cnt) in half_edges {
        for _ in 0..cnt {
            adj.entry(kb).or_default().push(ka);
        }
    }

    let mut outers: Vec<(f64, Vec<Vec3>, Vec<[f64; 2]>)> = Vec::new();
    let mut holes: Vec<(Vec<Vec3>, Vec<[f64; 2]>)> = Vec::new();
    while let Some(&start) = adj.keys().next() {
        let mut loop_keys = vec![start];
        let mut curr = start;
        loop {
            let (next_opt, empty) = if let Some(v) = adj.get_mut(&curr) {
                (v.pop(), v.is_empty())
            } else {
                (None, false)
            };
            if empty {
                adj.remove(&curr);
            }
            let Some(nxt) = next_opt else {
                break;
            };
            if nxt == start {
                break;
            }
            if loop_keys.len() > key_pts.len() + 2 {
                break;
            }
            loop_keys.push(nxt);
            curr = nxt;
        }
        if loop_keys.len() >= 3 {
            let loop_pts: Vec<Vec3> = loop_keys.iter().map(|k| key_pts[k]).collect();
            let proj: Vec<[f64; 2]> = loop_pts
                .iter()
                .map(|&p| [p.dot(u_axis), p.dot(v_axis)])
                .collect();
            let area2 = poly_signed_area_2d(&proj);
            if area2 > 1e-14 {
                outers.push((area2, loop_pts, proj));
            } else if area2 < -1e-14 {
                holes.push((loop_pts, proj));
            }
        }
    }

    type LoopPair = (Vec<Vec3>, Vec<[f64; 2]>);
    let mut attached: Vec<Vec<LoopPair>> = vec![Vec::new(); outers.len()];
    for (h3d, h2d) in holes {
        let probe = h2d[0];
        let mut best_oi = None;
        let mut best_area = f64::INFINITY;
        for (oi, (area2, _, o2d)) in outers.iter().enumerate() {
            if point_in_poly_2d(probe, o2d) && *area2 < best_area {
                best_area = *area2;
                best_oi = Some(oi);
            }
        }
        if let Some(oi) = best_oi {
            attached[oi].push((h3d, h2d));
        }
    }

    for ((_, o3d, o2d), hole_list) in outers.into_iter().zip(attached) {
        for t in triangulate_outer_with_holes(&o3d, &o2d, hole_list) {
            neg.push(t);
            pos.push([t[1], t[0], t[2]]);
        }
    }

    (neg, pos)
}

/// Exact Akenine-Möller separating-axis test for triangle vs axis-aligned box.
fn tri_overlaps_aabb(tri: [Vec3; 3], box_center: Vec3, half_ext: Vec3) -> bool {
    let v0 = tri[0] - box_center;
    let v1 = tri[1] - box_center;
    let v2 = tri[2] - box_center;
    let e0 = v1 - v0;
    let e1 = v2 - v1;
    let e2 = v0 - v2;

    let mut min_x = v0.x.min(v1.x).min(v2.x);
    let mut max_x = v0.x.max(v1.x).max(v2.x);
    if min_x > half_ext.x || max_x < -half_ext.x {
        return false;
    }
    min_x = v0.y.min(v1.y).min(v2.y);
    max_x = v0.y.max(v1.y).max(v2.y);
    if min_x > half_ext.y || max_x < -half_ext.y {
        return false;
    }
    min_x = v0.z.min(v1.z).min(v2.z);
    max_x = v0.z.max(v1.z).max(v2.z);
    if min_x > half_ext.z || max_x < -half_ext.z {
        return false;
    }

    // 9 edge-axis cross-product tests
    let axis_test = |a: f64, b: f64, p0: f64, p1: f64, r: f64| -> bool {
        let mn = p0.min(p1);
        let mx = p0.max(p1);
        let _ = (a, b);
        mn > r || mx < -r
    };
    for e in [e0, e1, e2] {
        let fex = e.x.abs();
        let fey = e.y.abs();
        let fez = e.z.abs();
        // X x e = (0, -e.z, e.y)
        {
            let p0 = -e.z * v0.y + e.y * v0.z;
            let p1 = -e.z * v1.y + e.y * v1.z;
            let p2 = -e.z * v2.y + e.y * v2.z;
            let r = fez * half_ext.y + fey * half_ext.z;
            if p0.min(p1).min(p2) > r || p0.max(p1).max(p2) < -r {
                return false;
            }
        }
        // Y x e = (e.z, 0, -e.x)
        {
            let p0 = e.z * v0.x - e.x * v0.z;
            let p1 = e.z * v1.x - e.x * v1.z;
            let p2 = e.z * v2.x - e.x * v2.z;
            let r = fez * half_ext.x + fex * half_ext.z;
            if p0.min(p1).min(p2) > r || p0.max(p1).max(p2) < -r {
                return false;
            }
        }
        // Z x e = (-e.y, e.x, 0)
        {
            let p0 = -e.y * v0.x + e.x * v0.y;
            let p1 = -e.y * v1.x + e.x * v1.y;
            let p2 = -e.y * v2.x + e.x * v2.y;
            let r = fey * half_ext.x + fex * half_ext.y;
            if axis_test(e.x, e.y, p0.min(p1).min(p2), p0.max(p1).max(p2), r) {
                return false;
            }
        }
    }

    // Triangle plane vs box
    let n = e0.cross(e1);
    let r = half_ext.x * n.x.abs() + half_ext.y * n.y.abs() + half_ext.z * n.z.abs();
    let d = n.dot(v0);
    d.abs() <= r
}

struct VoxelGrid {
    origin: Vec3,
    voxel_size: f64,
    dims: [usize; 3],
    occ: Vec<u8>,
    occupied_centers: Vec<Vec3>,
    surface_centers: Vec<Vec3>,
    vox_hull_vol: f64,
}

impl VoxelGrid {
    #[inline]
    fn idx(&self, ix: usize, iy: usize, iz: usize) -> usize {
        (ix * self.dims[1] + iy) * self.dims[2] + iz
    }

    #[inline]
    fn center(&self, ix: usize, iy: usize, iz: usize) -> Vec3 {
        Vec3::new(
            self.origin.x + (ix as f64 + 0.5) * self.voxel_size,
            self.origin.y + (iy as f64 + 0.5) * self.voxel_size,
            self.origin.z + (iz as f64 + 0.5) * self.voxel_size,
        )
    }

    fn from_tris(tris: &[[Vec3; 3]]) -> Option<Self> {
        if tris.is_empty() {
            return None;
        }
        let mut mn = Vec3::new(f64::INFINITY, f64::INFINITY, f64::INFINITY);
        let mut mx = Vec3::new(f64::NEG_INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY);
        for t in tris {
            for &p in t {
                mn.x = mn.x.min(p.x);
                mn.y = mn.y.min(p.y);
                mn.z = mn.z.min(p.z);
                mx.x = mx.x.max(p.x);
                mx.y = mx.y.max(p.y);
                mx.z = mx.z.max(p.z);
            }
        }
        let span = mx - mn;
        let max_span = span.x.max(span.y).max(span.z);
        if !max_span.is_finite() || max_span <= 1e-6 {
            return None;
        }
        let voxel_size = max_span / (VOXEL_TARGET_RES as f64);
        let dims = [
            ((span.x / voxel_size).ceil() as usize).clamp(1, VOXEL_MAX_AXIS),
            ((span.y / voxel_size).ceil() as usize).clamp(1, VOXEL_MAX_AXIS),
            ((span.z / voxel_size).ceil() as usize).clamp(1, VOXEL_MAX_AXIS),
        ];
        let total = dims[0] * dims[1] * dims[2];
        let mut grid = Self {
            origin: mn,
            voxel_size,
            dims,
            occ: vec![0u8; total],
            occupied_centers: Vec::new(),
            surface_centers: Vec::new(),
            vox_hull_vol: 0.0,
        };

        // 1. Conservative surface voxelization
        let half_ext = Vec3::new(0.52 * voxel_size, 0.52 * voxel_size, 0.52 * voxel_size);
        for &tri in tris {
            let tmin_x = tri[0].x.min(tri[1].x).min(tri[2].x);
            let tmax_x = tri[0].x.max(tri[1].x).max(tri[2].x);
            let tmin_y = tri[0].y.min(tri[1].y).min(tri[2].y);
            let tmax_y = tri[0].y.max(tri[1].y).max(tri[2].y);
            let tmin_z = tri[0].z.min(tri[1].z).min(tri[2].z);
            let tmax_z = tri[0].z.max(tri[1].z).max(tri[2].z);

            let ix0 = (((tmin_x - mn.x) / voxel_size).floor() as isize)
                .clamp(0, dims[0] as isize - 1) as usize;
            let ix1 = (((tmax_x - mn.x) / voxel_size).floor() as isize)
                .clamp(0, dims[0] as isize - 1) as usize;
            let iy0 = (((tmin_y - mn.y) / voxel_size).floor() as isize)
                .clamp(0, dims[1] as isize - 1) as usize;
            let iy1 = (((tmax_y - mn.y) / voxel_size).floor() as isize)
                .clamp(0, dims[1] as isize - 1) as usize;
            let iz0 = (((tmin_z - mn.z) / voxel_size).floor() as isize)
                .clamp(0, dims[2] as isize - 1) as usize;
            let iz1 = (((tmax_z - mn.z) / voxel_size).floor() as isize)
                .clamp(0, dims[2] as isize - 1) as usize;

            for ix in ix0..=ix1 {
                for iy in iy0..=iy1 {
                    for iz in iz0..=iz1 {
                        let id = grid.idx(ix, iy, iz);
                        if grid.occ[id] == 0
                            && tri_overlaps_aabb(tri, grid.center(ix, iy, iz), half_ext)
                        {
                            grid.occ[id] = 1;
                        }
                    }
                }
            }
        }

        // 2. Z-column parity fill for solid interior voxels (with small irrational offset)
        let jx = 0.137 * voxel_size;
        let jy = 0.293 * voxel_size;
        let mut z_hits = Vec::with_capacity(16);
        for ix in 0..dims[0] {
            let rx = mn.x + (ix as f64 + 0.5) * voxel_size + jx;
            for iy in 0..dims[1] {
                let ry = mn.y + (iy as f64 + 0.5) * voxel_size + jy;
                z_hits.clear();
                for &tri in tris {
                    let tmin_x = tri[0].x.min(tri[1].x).min(tri[2].x);
                    let tmax_x = tri[0].x.max(tri[1].x).max(tri[2].x);
                    if rx < tmin_x || rx > tmax_x {
                        continue;
                    }
                    let tmin_y = tri[0].y.min(tri[1].y).min(tri[2].y);
                    let tmax_y = tri[0].y.max(tri[1].y).max(tri[2].y);
                    if ry < tmin_y || ry > tmax_y {
                        continue;
                    }
                    let a = [tri[0].x, tri[0].y];
                    let b = [tri[1].x, tri[1].y];
                    let c = [tri[2].x, tri[2].y];
                    let area2 = orient_2d(a, b, c);
                    if area2.abs() <= 1e-14 {
                        continue;
                    }
                    let p = [rx, ry];
                    let w0 = orient_2d(b, c, p) / area2;
                    let w1 = orient_2d(c, a, p) / area2;
                    let w2 = orient_2d(a, b, p) / area2;
                    if w0 >= 0.0 && w1 >= 0.0 && w2 >= 0.0 {
                        let z = w0 * tri[0].z + w1 * tri[1].z + w2 * tri[2].z;
                        z_hits.push(z);
                    }
                }
                if z_hits.len() < 2 {
                    continue;
                }
                z_hits.sort_by(f64::total_cmp);
                for pair in z_hits.chunks_exact(2) {
                    let z0 = pair[0];
                    let z1 = pair[1];
                    if z1 - z0 <= 1e-9 {
                        continue;
                    }
                    for iz in 0..dims[2] {
                        let cz = mn.z + (iz as f64 + 0.5) * voxel_size;
                        if cz > z0 && cz < z1 {
                            let id = grid.idx(ix, iy, iz);
                            if grid.occ[id] == 0 {
                                grid.occ[id] = 2;
                            }
                        }
                    }
                }
            }
        }

        // Collect occupied and boundary-surface voxel centers
        for ix in 0..dims[0] {
            for iy in 0..dims[1] {
                for iz in 0..dims[2] {
                    if grid.occ[grid.idx(ix, iy, iz)] == 0 {
                        continue;
                    }
                    let c = grid.center(ix, iy, iz);
                    grid.occupied_centers.push(c);
                    let is_boundary = ix == 0
                        || iy == 0
                        || iz == 0
                        || ix + 1 == dims[0]
                        || iy + 1 == dims[1]
                        || iz + 1 == dims[2]
                        || grid.occ[grid.idx(ix - 1, iy, iz)] == 0
                        || grid.occ[grid.idx(ix + 1, iy, iz)] == 0
                        || grid.occ[grid.idx(ix, iy - 1, iz)] == 0
                        || grid.occ[grid.idx(ix, iy + 1, iz)] == 0
                        || grid.occ[grid.idx(ix, iy, iz - 1)] == 0
                        || grid.occ[grid.idx(ix, iy, iz + 1)] == 0;
                    if is_boundary {
                        grid.surface_centers.push(c);
                    }
                }
            }
        }
        if grid.occupied_centers.len() < 8 {
            return None;
        }
        let sampled = stride_sample(&grid.surface_centers, 160);
        grid.vox_hull_vol = quickhull_3d(&sampled)
            .map(|(v, t)| signed_mesh_volume(&v, &t))
            .unwrap_or_else(|| (grid.occupied_centers.len() as f64) * voxel_size.powi(3))
            .max(1e-11);
        Some(grid)
    }
}

fn stride_sample(pts: &[Vec3], max_n: usize) -> Vec<Vec3> {
    if pts.len() <= max_n || max_n == 0 {
        return pts.to_vec();
    }
    let mut out = Vec::with_capacity(max_n);
    for i in 0..max_n {
        let idx = (i * pts.len()) / max_n;
        out.push(pts[idx]);
    }
    out
}

#[derive(Clone)]
struct PlaneCandidate {
    ax_idx: usize,
    normal: Vec3,
    d: f64,
    voxel_score: f64,
    balance_score: f64,
}

fn deduplicate_axes(raw_axes: &[Vec3]) -> Vec<Vec3> {
    let mut axes: Vec<Vec3> = Vec::with_capacity(raw_axes.len());
    for &ax in raw_axes {
        let n = ax.normalized();
        if n.len_sq() < 0.5 {
            continue;
        }
        if !axes.iter().any(|&prev| prev.dot(n).abs() > 0.995) {
            axes.push(n);
        }
    }
    axes
}

/// Discover voxel-guided candidate split planes using cross-sectional step transitions,
/// slice concavity/void profiles, and balanced quartile/midplane candidates, ranked by
/// V-HACD-style voxel hull volume + balance objective.
fn discover_voxel_guided_planes(
    pts: &[Vec3],
    grid: Option<&VoxelGrid>,
    axes: &[Vec3],
) -> Vec<PlaneCandidate> {
    let mut candidates: Vec<PlaneCandidate> = Vec::new();

    if let Some(vg) = grid {
        let total_occ = vg.occupied_centers.len() as f64;
        for (ax_idx, &axis) in axes.iter().enumerate() {
            let ref_v = if axis.x.abs() < 0.9 { Vec3::X } else { Vec3::Y };
            let u_ax = ref_v.cross(axis).normalized();
            let v_ax = axis.cross(u_ax).normalized();

            let mut mn = f64::INFINITY;
            let mut mx = f64::NEG_INFINITY;
            for &p in &vg.occupied_centers {
                let proj = p.dot(axis);
                mn = mn.min(proj);
                mx = mx.max(proj);
            }
            let span = mx - mn;
            if span <= 1e-4 {
                continue;
            }

            const BINS: usize = 20;
            let mut bin_count = [0usize; BINS];
            let mut bin_umin = [f64::INFINITY; BINS];
            let mut bin_umax = [f64::NEG_INFINITY; BINS];
            let mut bin_vmin = [f64::INFINITY; BINS];
            let mut bin_vmax = [f64::NEG_INFINITY; BINS];

            for &p in &vg.occupied_centers {
                let t = ((p.dot(axis) - mn) / span).clamp(0.0, 0.999999);
                let b = (t * (BINS as f64)) as usize;
                bin_count[b] += 1;
                let u = p.dot(u_ax);
                let v = p.dot(v_ax);
                bin_umin[b] = bin_umin[b].min(u);
                bin_umax[b] = bin_umax[b].max(u);
                bin_vmin[b] = bin_vmin[b].min(v);
                bin_vmax[b] = bin_vmax[b].max(v);
            }

            // Find top cross-sectional step transitions (notches / L-corners / lintels)
            let mut steps: Vec<(isize, f64)> = Vec::new();
            let mut voids: Vec<(f64, f64)> = Vec::new();
            let cell_area = vg.voxel_size * vg.voxel_size;
            for b in 1..BINS {
                if bin_count[b] > 0 || bin_count[b - 1] > 0 {
                    let delta = (bin_count[b] as isize - bin_count[b - 1] as isize).abs();
                    let frac = (b as f64) / (BINS as f64);
                    if (0.12..=0.88).contains(&frac) {
                        steps.push((delta, mn + span * frac));
                    }
                }
            }
            for b in 2..(BINS - 2) {
                if bin_count[b] > 0 {
                    let rect_area = (bin_umax[b] - bin_umin[b] + vg.voxel_size)
                        * (bin_vmax[b] - bin_vmin[b] + vg.voxel_size);
                    let filled_area = (bin_count[b] as f64) * cell_area;
                    let void_area = (rect_area - filled_area).max(0.0);
                    let frac = (b as f64 + 0.5) / (BINS as f64);
                    voids.push((void_area, mn + span * frac));
                }
            }
            steps.sort_by_key(|a| std::cmp::Reverse(a.0));
            voids.sort_by(|a, b| b.0.total_cmp(&a.0));

            let mut offsets: Vec<f64> = Vec::new();
            for frac in [0.33, 0.5, 0.67] {
                offsets.push(mn + span * frac);
            }
            for &(_, off) in steps.iter().take(2) {
                offsets.push(off);
            }
            if let Some(&(_, off)) = voids.first() {
                offsets.push(off);
            }

            // Deduplicate close offsets along this axis
            let min_gap = span * 0.04;
            let mut unique_offsets: Vec<f64> = Vec::new();
            for off in offsets {
                if !unique_offsets.iter().any(|&u| (u - off).abs() < min_gap) {
                    unique_offsets.push(off);
                }
            }

            for off in unique_offsets {
                let d = -off;
                let mut neg_surf = Vec::new();
                let mut pos_surf = Vec::new();
                let mut neg_cnt = 0usize;
                let mut pos_cnt = 0usize;
                for &p in &vg.occupied_centers {
                    if axis.dot(p) + d <= 0.0 {
                        neg_cnt += 1;
                    } else {
                        pos_cnt += 1;
                    }
                }
                if (neg_cnt as f64) < total_occ * 0.05 || (pos_cnt as f64) < total_occ * 0.05 {
                    continue;
                }
                for &p in &vg.surface_centers {
                    let sd = axis.dot(p) + d;
                    if sd <= 0.5 * vg.voxel_size {
                        neg_surf.push(p);
                    }
                    if sd >= -0.5 * vg.voxel_size {
                        pos_surf.push(p);
                    }
                }
                let n_sample = stride_sample(&neg_surf, 100);
                let p_sample = stride_sample(&pos_surf, 100);
                let Some((nhv, nht)) = quickhull_3d(&n_sample) else {
                    continue;
                };
                let Some((phv, pht)) = quickhull_3d(&p_sample) else {
                    continue;
                };
                let hv_sum = signed_mesh_volume(&nhv, &nht) + signed_mesh_volume(&phv, &pht);
                let imbal = ((neg_cnt as f64) - (pos_cnt as f64)).abs() / total_occ;
                let score = hv_sum + 0.04 * imbal * vg.vox_hull_vol;
                candidates.push(PlaneCandidate {
                    ax_idx,
                    normal: axis,
                    d,
                    voxel_score: score,
                    balance_score: (neg_cnt.min(pos_cnt)) as f64,
                });
            }
        }
    }

    // Fallback or supplement if voxelization couldn't generate candidates (e.g. ultra-thin slab)
    if candidates.is_empty() {
        for (ax_idx, &axis) in axes.iter().enumerate() {
            let mut ax_mn = f64::INFINITY;
            let mut ax_mx = f64::NEG_INFINITY;
            for &p in pts {
                let d = p.dot(axis);
                ax_mn = ax_mn.min(d);
                ax_mx = ax_mx.max(d);
            }
            let span = ax_mx - ax_mn;
            if span > 1e-4 {
                for frac in [0.33, 0.5, 0.67] {
                    candidates.push(PlaneCandidate {
                        ax_idx,
                        normal: axis,
                        d: -(ax_mn + span * frac),
                        voxel_score: 0.0,
                        balance_score: 1.0 - (frac - 0.5).abs(),
                    });
                }
            }
        }
    }

    // Sort by voxel_score ascending, keeping top 8 overall plus best-balanced per axis
    candidates.sort_by(|a, b| a.voxel_score.total_cmp(&b.voxel_score));
    let mut selected: Vec<PlaneCandidate> = Vec::new();
    let mut per_axis_best_bal: Vec<Option<PlaneCandidate>> = vec![None; axes.len()];
    for c in &candidates {
        if per_axis_best_bal[c.ax_idx]
            .as_ref()
            .is_none_or(|cur| c.balance_score > cur.balance_score)
        {
            per_axis_best_bal[c.ax_idx] = Some(c.clone());
        }
    }
    for c in candidates.into_iter().take(8) {
        selected.push(c);
    }
    for opt in per_axis_best_bal.into_iter().flatten() {
        let dup = selected
            .iter()
            .any(|s| s.ax_idx == opt.ax_idx && (s.d - opt.d).abs() < 1e-5);
        if !dup {
            selected.push(opt);
        }
    }
    selected
}

fn build_validated_piece(
    comp_order: usize,
    tris: Vec<[Vec3; 3]>,
    cfg: &CollisionConfig,
    depth: usize,
) -> Option<DecompPiece> {
    if tris.len() < 4 {
        return None;
    }
    let mesh_vol = tri_soup_volume_zup(&tris);
    if mesh_vol <= 1e-11 {
        return None;
    }
    let pts: Vec<Vec3> = tris.iter().flat_map(|t| t.iter().copied()).collect();
    // Discard flat/coplanar grazing slivers during recursive splits before thickness padding
    if depth > 0 && quickhull_3d(&pts).is_none() {
        return None;
    }
    let (hv, ht, uncapped_hull_vol) = build_capped_quickhull(&pts, cfg)?;
    if verify_closed_outward_convex_hull_zup(&hv, &ht).is_err() {
        return None;
    }
    let uncapped_hull_vol = uncapped_hull_vol.max(1e-11);
    let concavity = ((uncapped_hull_vol - mesh_vol) / uncapped_hull_vol).clamp(0.0, 1.0);
    let vhacd_concavity = vhacd_equivalent_radius(uncapped_hull_vol, mesh_vol);
    Some(DecompPiece {
        comp_order,
        tris,
        hull_verts: hv,
        hull_tris: ht,
        uncapped_hull_vol,
        mesh_vol,
        concavity,
        vhacd_concavity,
        depth,
        unsplit_tried: false,
    })
}

fn find_single_split(
    piece: &DecompPiece,
    cfg: &CollisionConfig,
) -> Option<(DecompPiece, DecompPiece, f64)> {
    let pts: Vec<Vec3> = piece.tris.iter().flat_map(|t| t.iter().copied()).collect();
    let pca = pca_orthonormal_basis(&pts);
    let axes = deduplicate_axes(&[Vec3::X, Vec3::Y, Vec3::Z, pca[0], pca[1], pca[2]]);
    let grid = VoxelGrid::from_tris(&piece.tris);
    let planes = discover_voxel_guided_planes(&pts, grid.as_ref(), &axes);

    let mut best_pair: Option<(DecompPiece, DecompPiece, f64)> = None;
    let mut best_cost = piece.uncapped_hull_vol * 0.98;

    for cand in planes {
        let (neg, pos) = split_tri_soup_by_plane(&piece.tris, cand.normal, cand.d);
        if neg.len() < 4 || pos.len() < 4 {
            continue;
        }
        let vn = tri_soup_volume_zup(&neg);
        let vp = tri_soup_volume_zup(&pos);
        if vn < piece.mesh_vol * 0.04 || vp < piece.mesh_vol * 0.04 {
            continue;
        }
        let Some(left) = build_validated_piece(piece.comp_order, neg, cfg, piece.depth + 1) else {
            continue;
        };
        let Some(right) = build_validated_piece(piece.comp_order, pos, cfg, piece.depth + 1) else {
            continue;
        };
        let total_hull_vol = left.uncapped_hull_vol + right.uncapped_hull_vol;
        if total_hull_vol < best_cost {
            best_cost = total_hull_vol;
            best_pair = Some((left, right, total_hull_vol));
        }
    }
    best_pair
}

/// 2-level lookahead for symmetric hollow rings/pipes/tori where a single cut splits an annulus
/// into two 180-degree semi-annuli whose convex hulls still bridge the bore until cut a second time.
fn find_two_level_split(
    piece: &DecompPiece,
    cfg: &CollisionConfig,
    max_new_pieces: usize,
) -> Option<Vec<DecompPiece>> {
    if max_new_pieces < 3 {
        return None;
    }
    let pts: Vec<Vec3> = piece.tris.iter().flat_map(|t| t.iter().copied()).collect();
    let pca = pca_orthonormal_basis(&pts);
    let axes = deduplicate_axes(&[Vec3::X, Vec3::Y, Vec3::Z, pca[0], pca[1], pca[2]]);
    let grid = VoxelGrid::from_tris(&piece.tris);
    let planes = discover_voxel_guided_planes(&pts, grid.as_ref(), &axes);

    // Pick at most one best-balanced initial split per axis (that doesn't inflate hull vol > 1.01x)
    let mut best_per_axis: Vec<Option<(f64, DecompPiece, DecompPiece)>> = vec![None; axes.len()];
    for cand in planes {
        let (neg, pos) = split_tri_soup_by_plane(&piece.tris, cand.normal, cand.d);
        if neg.len() < 4 || pos.len() < 4 {
            continue;
        }
        let vn = tri_soup_volume_zup(&neg);
        let vp = tri_soup_volume_zup(&pos);
        if vn < piece.mesh_vol * 0.05 || vp < piece.mesh_vol * 0.05 {
            continue;
        }
        let Some(left) = build_validated_piece(piece.comp_order, neg, cfg, piece.depth + 1) else {
            continue;
        };
        let Some(right) = build_validated_piece(piece.comp_order, pos, cfg, piece.depth + 1) else {
            continue;
        };
        if left.uncapped_hull_vol + right.uncapped_hull_vol > piece.uncapped_hull_vol * 1.01 {
            continue;
        }
        let balance = vn.min(vp);
        if best_per_axis[cand.ax_idx]
            .as_ref()
            .is_none_or(|(b, _, _)| balance > *b)
        {
            best_per_axis[cand.ax_idx] = Some((balance, left, right));
        }
    }

    let mut best_sub_vol = piece.uncapped_hull_vol * 0.98;
    let mut best_sub: Option<Vec<DecompPiece>> = None;

    for (_, left, right) in best_per_axis.into_iter().flatten() {
        let mut group = Vec::with_capacity(4);
        if let Some((l0, l1, _)) = find_single_split(&left, cfg) {
            group.push(l0);
            group.push(l1);
        } else {
            group.push(left);
        }
        if let Some((r0, r1, _)) = find_single_split(&right, cfg) {
            group.push(r0);
            group.push(r1);
        } else {
            group.push(right);
        }
        if group.len() >= 2 && group.len() <= max_new_pieces {
            let sub_vol: f64 = group.iter().map(|p| p.uncapped_hull_vol).sum();
            if sub_vol < best_sub_vol {
                best_sub_vol = sub_vol;
                best_sub = Some(group);
            }
        }
    }

    best_sub
}

/// Decompose all concave components jointly under a strict global `total_budget` (`<= max_hulls`),
/// guaranteeing every component receives at least 1 closed outward convex hull and prioritizing
/// splits by highest V-HACD volume concavity deficit across all components.
pub(crate) fn decompose_components_within_budget(
    inputs: Vec<DecompInput>,
    cfg: &CollisionConfig,
    total_budget: usize,
) -> Result<(Vec<(usize, HullEntry)>, DecompSummary), String> {
    let input_components = inputs.len();
    if input_components == 0 {
        return Ok((
            Vec::new(),
            DecompSummary {
                algorithm: "voxel-guided triangle BSP (V-HACD-style)",
                input_components: 0,
                output_hulls: 0,
                max_concavity: 0.0,
                max_vhacd_concavity_m: 0.0,
            },
        ));
    }
    if total_budget < input_components {
        return Err(format!(
            "cannot cover {input_components} components within remaining hull budget {total_budget}"
        ));
    }

    let mut pieces: Vec<DecompPiece> = Vec::with_capacity(input_components);
    for inp in inputs {
        let (hv, ht, conc) = inp.base_hull;
        verify_closed_outward_convex_hull_zup(&hv, &ht)?;
        let uncapped_hull_vol = inp.uncapped_hull_vol.max(1e-11);
        let mesh_vol = inp.mesh_vol.max(1e-11);
        pieces.push(DecompPiece {
            comp_order: inp.comp_order,
            tris: inp.tris,
            hull_verts: hv,
            hull_tris: ht,
            uncapped_hull_vol,
            mesh_vol,
            concavity: conc,
            vhacd_concavity: vhacd_equivalent_radius(uncapped_hull_vol, mesh_vol),
            depth: 0,
            unsplit_tried: false,
        });
    }

    // Global best-first priority loop: split the piece with the largest concave volume excess.
    while pieces.len() < total_budget {
        let mut best_pi: Option<usize> = None;
        let mut best_excess = 0.0f64;
        for (i, p) in pieces.iter().enumerate() {
            if p.unsplit_tried
                || p.concavity <= cfg.decompose_concavity
                || p.depth >= MAX_DECOMP_DEPTH
                || p.tris.len() < 4
            {
                continue;
            }
            let excess = (p.uncapped_hull_vol - p.mesh_vol).max(0.0);
            if excess > best_excess {
                best_excess = excess;
                best_pi = Some(i);
            }
        }
        let Some(pi) = best_pi else {
            break;
        };

        let remaining_extra = total_budget - pieces.len();
        if let Some((left, right, _)) = find_single_split(&pieces[pi], cfg) {
            pieces.remove(pi);
            pieces.insert(pi, right);
            pieces.insert(pi, left);
            continue;
        }

        if pieces[pi].depth <= 1 && remaining_extra >= 2 {
            let max_group = 1 + remaining_extra;
            if let Some(group) = find_two_level_split(&pieces[pi], cfg, max_group) {
                pieces.remove(pi);
                for (offset, child) in group.into_iter().enumerate() {
                    pieces.insert(pi + offset, child);
                }
                continue;
            }
        }

        pieces[pi].unsplit_tried = true;
    }

    let max_concavity = pieces.iter().map(|p| p.concavity).fold(0.0f64, f64::max);
    let max_vhacd_concavity_m = pieces
        .iter()
        .map(|p| p.vhacd_concavity)
        .fold(0.0f64, f64::max);
    let output_hulls = pieces.len();

    let out = pieces
        .into_iter()
        .map(|p| (p.comp_order, (p.hull_verts, p.hull_tris, p.concavity)))
        .collect();

    Ok((
        out,
        DecompSummary {
            algorithm: "voxel-guided triangle BSP (V-HACD-style)",
            input_components,
            output_hulls,
            max_concavity,
            max_vhacd_concavity_m,
        },
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use forma_core::boolean::{boolean_op, BoolOp};
    use forma_core::mesh::PolyMesh;
    use forma_core::primitives::{make_box, make_cylinder, make_pipe};

    fn mesh_to_tri_soup(m: &PolyMesh) -> Vec<[Vec3; 3]> {
        let mut tris = Vec::new();
        for fi in 0..m.faces.len() {
            for [a, b, c] in m.triangulate_face(fi) {
                tris.push([m.verts[a], m.verts[b], m.verts[c]]);
            }
        }
        tris
    }

    #[test]
    fn split_annular_pipe_conserves_volume_exactly() {
        let pipe = make_pipe(1.0, 0.6, 2.0, 24, 0).unwrap();
        let soup = mesh_to_tri_soup(&pipe);
        let mesh_vol = tri_soup_volume_zup(&soup);

        // Slice across the annular cross-section at z = 0.25
        let (neg, pos) = split_tri_soup_by_plane(&soup, Vec3::Z, -0.25);
        let vn = tri_soup_volume_zup(&neg);
        let vp = tri_soup_volume_zup(&pos);
        assert!(
            (vn + vp - mesh_vol).abs() < 1e-4,
            "annular split volume mismatch: vn={vn} vp={vp} sum={} orig={mesh_vol}",
            vn + vp
        );
    }

    #[test]
    fn split_u_channel_conserves_volume_exactly() {
        let outer = make_box(2.0, 1.0, 1.5, 0);
        let mut cut = make_box(1.0, 1.5, 1.2, 1);
        cut.translate(Vec3::new(0.0, 0.0, 0.45));
        let ch = boolean_op(&outer, &cut, BoolOp::Difference, None, 2).unwrap();
        let soup = mesh_to_tri_soup(&ch);
        let mesh_vol = tri_soup_volume_zup(&soup);

        // Slice across both disconnected legs at z = 0.2
        let (neg, pos) = split_tri_soup_by_plane(&soup, Vec3::Z, -0.2);
        let vn = tri_soup_volume_zup(&neg);
        let vp = tri_soup_volume_zup(&pos);
        assert!(
            (vn + vp - mesh_vol).abs() < 1e-5,
            "U-channel split volume mismatch: vn={vn} vp={vp} sum={} orig={mesh_vol}",
            vn + vp
        );
    }

    #[test]
    fn split_multi_hole_plate_conserves_volume_exactly() {
        let plate = make_box(4.0, 2.0, 1.0, 0);
        let mut h1 = make_cylinder(0.35, 2.0, 16, 1);
        h1.translate(Vec3::new(-0.9, 0.0, 0.0));
        let mut h2 = make_cylinder(0.35, 2.0, 16, 2);
        h2.translate(Vec3::new(0.9, 0.0, 0.0));
        let p1 = boolean_op(&plate, &h1, BoolOp::Difference, None, 3).unwrap();
        let p2 = boolean_op(&p1, &h2, BoolOp::Difference, None, 4).unwrap();
        let soup = mesh_to_tri_soup(&p2);
        let mesh_vol = tri_soup_volume_zup(&soup);

        // Cut across both holes simultaneously at z = 0.1 so second hole ray crosses bridge region
        let (neg, pos) = split_tri_soup_by_plane(&soup, Vec3::Z, -0.1);
        let vn = tri_soup_volume_zup(&neg);
        let vp = tri_soup_volume_zup(&pos);
        assert!(
            (vn + vp - mesh_vol).abs() < 1e-4,
            "multi-hole split volume mismatch: vn={vn} vp={vp} sum={} orig={mesh_vol}",
            vn + vp
        );
    }
}
