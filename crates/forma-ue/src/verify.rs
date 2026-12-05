//! Independent binary GLB 2.0 & OpenUSD ASCII (`.usda`) preflight validator (`forma-ue verify`).
//!
//! - Parses `.glb` binary chunks, JSON scene graph, accessors, materials, and geometry buffers directly.
//! - Parses `.usda` text with a standalone recursive-descent OpenUSD ASCII parser (handling comments,
//!   multi-line arrays, metadata, `variantSet "LOD"`, `UsdPreviewSurface`, `UsdGeomSubset`, and
//!   name-independent `PhysicsCollisionAPI` / `PhysicsMeshCollisionAPI` schemas).
//! - Validates numeric finiteness, counts, normals, UV0, lightmap UV1 (`[0,1]^2` + Sutherland-Hodgman
//!   overlap), MikkTSpace tangent orthogonality, material alpha/Nanite policy, closed outward-wound
//!   convex collision hulls, root identity scale, physical extents, and modular grid alignment.

use crate::hygiene::aabb_f32;
use crate::{DiagLevel, Diagnostic, ExportProfile};
use forma_core::boolean::{check_overlapping_components, OverlapCheck};
use forma_core::math::{Aabb, Vec3};
use forma_core::mesh::PolyMesh;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::{BTreeMap, BTreeSet};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VerifyReport {
    pub ok: bool,
    pub format: String,
    pub meshes: usize,
    pub render_tris: usize,
    pub colliders: usize,
    pub diagnostics: Vec<Diagnostic>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VerifyOptions {
    pub profile: Option<ExportProfile>,
    pub strict: bool,
    pub require_collision: bool,
    pub max_hulls: usize,
    pub max_hull_verts: usize,
    pub max_materials: usize,
    pub grid_cm: Option<f32>,
}

impl Default for VerifyOptions {
    fn default() -> Self {
        Self {
            profile: None,
            strict: false,
            require_collision: false,
            max_hulls: 32,
            max_hull_verts: 16,
            max_materials: 4,
            grid_cm: None,
        }
    }
}

impl VerifyOptions {
    pub fn for_profile(profile: ExportProfile) -> Self {
        let (max_hulls, max_materials) = match profile {
            ExportProfile::Mobile => (8, 2),
            ExportProfile::Classic | ExportProfile::Nanite => (32, 4),
        };
        Self {
            profile: Some(profile),
            strict: false,
            require_collision: true,
            max_hulls,
            max_hull_verts: 16,
            max_materials,
            grid_cm: None,
        }
    }
}

fn push_err(diags: &mut Vec<Diagnostic>, code: &str, msg: impl Into<String>) {
    diags.push(Diagnostic {
        level: DiagLevel::Error,
        code: code.into(),
        message: msg.into(),
    });
}

fn push_warn(diags: &mut Vec<Diagnostic>, code: &str, msg: impl Into<String>) {
    diags.push(Diagnostic {
        level: DiagLevel::Warn,
        code: code.into(),
        message: msg.into(),
    });
}

fn push_policy(diags: &mut Vec<Diagnostic>, strict: bool, code: &str, msg: impl Into<String>) {
    if strict {
        push_err(diags, code, msg);
    } else {
        push_warn(diags, code, msg);
    }
}

// ============================================================================
// Shared Tier 1 Geometry, Hull, UV & Studio Policy Checks
// ============================================================================

fn position_key(p: [f32; 3]) -> [u32; 3] {
    p.map(|value| if value == 0.0 { 0 } else { value.to_bits() })
}

/// Verify closed watertight manifoldness, positive outward volume, half-space convexity,
/// vertex budget, and minimum thickness on a collision hull in meters.
pub(crate) fn verify_hull_geometry(
    name: &str,
    pos: &[[f32; 3]],
    inds: &[u32],
    metres_per_unit: f64,
    opts: &VerifyOptions,
    diags: &mut Vec<Diagnostic>,
) {
    if pos.is_empty() || inds.is_empty() {
        push_err(diags, "COLLIDER_EMPTY", format!("{name}: empty collider"));
        return;
    }
    if pos.len() > opts.max_hull_verts {
        push_err(
            diags,
            "CHAOS_HULL_VERTS",
            format!(
                "{name}: {} verts > {} max_hull_verts",
                pos.len(),
                opts.max_hull_verts
            ),
        );
    }
    if pos.len() < 4 || inds.len() < 12 || inds.len() % 3 != 0 {
        push_err(
            diags,
            "COLLIDER_NOT_CLOSED",
            format!("{name}: collider needs >= 4 verts and >= 4 triangles to form a closed hull"),
        );
        return;
    }

    // Weld by exact position so both shared-vertex and split-face box colliders
    // are checked accurately for closed watertight manifold edges.
    let mut key_to_id: BTreeMap<[u32; 3], usize> = BTreeMap::new();
    let mut vert_id = Vec::with_capacity(pos.len());
    for p in pos {
        if !p[0].is_finite() || !p[1].is_finite() || !p[2].is_finite() {
            push_err(
                diags,
                "COLLIDER_NAN",
                format!("{name}: non-finite collider position"),
            );
            return;
        }
        let next = key_to_id.len();
        let id = *key_to_id.entry(position_key(*p)).or_insert(next);
        vert_id.push(id);
    }

    let mut dir_edges: BTreeMap<(usize, usize), usize> = BTreeMap::new();
    let (min, max) = aabb_f32(pos);
    let ext = (Vec3::from_array(max.map(f64::from)) - Vec3::from_array(min.map(f64::from)))
        * metres_per_unit;
    let convex_tol = (1e-4_f64).max(1e-5 * ext.len());
    let points: Vec<_> = pos
        .iter()
        .map(|p| Vec3::from_array(p.map(f64::from)) * metres_per_unit)
        .collect();
    let origin = points[0];
    let mut vol6 = 0.0f64;
    let mut bad_convex = false;
    let mut degen_tri = false;

    for tri in inds.chunks_exact(3) {
        let i0 = tri[0] as usize;
        let i1 = tri[1] as usize;
        let i2 = tri[2] as usize;
        if i0 >= pos.len() || i1 >= pos.len() || i2 >= pos.len() {
            push_err(
                diags,
                "COLLIDER_IDX_OOB",
                format!("{name}: collider index out of bounds"),
            );
            return;
        }
        let w0 = vert_id[i0];
        let w1 = vert_id[i1];
        let w2 = vert_id[i2];
        if w0 == w1 || w1 == w2 || w2 == w0 {
            degen_tri = true;
        } else {
            *dir_edges.entry((w0, w1)).or_insert(0) += 1;
            *dir_edges.entry((w1, w2)).or_insert(0) += 1;
            *dir_edges.entry((w2, w0)).or_insert(0) += 1;
        }

        let [a, b, c] = [points[i0], points[i1], points[i2]];
        vol6 += (a - origin).dot((b - origin).cross(c - origin));

        let normal = (b - a).cross(c - a);
        let len = normal.len();
        if len <= 1e-12 {
            degen_tri = true;
        } else if !bad_convex {
            let unit_normal = normal / len;
            bad_convex = points
                .iter()
                .any(|&point| unit_normal.dot(point - a) > convex_tol);
        }
    }

    if degen_tri {
        push_err(
            diags,
            "COLLIDER_DEGENERATE",
            format!("{name}: collider has degenerate triangles"),
        );
    }

    let mut open_or_nm = false;
    for (&(u, v), &cnt) in &dir_edges {
        if cnt != 1 || dir_edges.get(&(v, u)).copied().unwrap_or(0) != 1 {
            open_or_nm = true;
            break;
        }
    }
    if open_or_nm {
        push_err(
            diags,
            "COLLIDER_NOT_CLOSED",
            format!("{name}: collider is not a closed watertight manifold"),
        );
    }
    if vol6 <= 1e-12 {
        push_err(
            diags,
            "COLLIDER_WINDING",
            format!("{name}: inward/zero collider volume"),
        );
    }
    if bad_convex {
        push_err(
            diags,
            "COLLIDER_NONCONVEX",
            format!("{name}: hull failed half-space convexity check"),
        );
    }
    let min_ext = ext.x.min(ext.y).min(ext.z);
    if min_ext < 0.008 {
        push_policy(
            diags,
            opts.strict,
            "COLLIDER_SLIVER",
            format!("{name}: minimum extent {min_ext:.4}m < 0.008m risks Chaos culling"),
        );
    }
}

/// Check triangle area, unit normals, and UV0 finiteness/non-degeneracy on a render primitive (positions in meters).
fn check_render_prim_geometry_m(
    mname: &str,
    pos: &[[f32; 3]],
    inds: &[u32],
    nrms: &[[f32; 3]],
    uv0: &[[f32; 2]],
    opts: &VerifyOptions,
    diags: &mut Vec<Diagnostic>,
) {
    let mut bad_norm = false;
    for n in nrms {
        if !n[0].is_finite() || !n[1].is_finite() || !n[2].is_finite() {
            bad_norm = true;
            break;
        }
        let l = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
        if (l - 1.0).abs() > 1e-3 {
            bad_norm = true;
            break;
        }
    }
    if bad_norm {
        push_err(
            diags,
            "BAD_NORMAL",
            format!("{mname}: non-finite or non-unit normal"),
        );
    }

    for uv in uv0 {
        if !uv[0].is_finite() || !uv[1].is_finite() {
            push_err(
                diags,
                "UV0_NON_FINITE",
                format!("{mname}: non-finite UV0 coordinate"),
            );
            break;
        }
    }

    let mut degen_geo = 0usize;
    let mut degen_uv0 = 0usize;
    for tri in inds.chunks_exact(3) {
        let i0 = tri[0] as usize;
        let i1 = tri[1] as usize;
        let i2 = tri[2] as usize;
        if i0 == i1 || i1 == i2 || i2 == i0 {
            degen_geo += 1;
            continue;
        }
        let a = pos[i0];
        let b = pos[i1];
        let c = pos[i2];
        let ab = [
            b[0] as f64 - a[0] as f64,
            b[1] as f64 - a[1] as f64,
            b[2] as f64 - a[2] as f64,
        ];
        let ac = [
            c[0] as f64 - a[0] as f64,
            c[1] as f64 - a[1] as f64,
            c[2] as f64 - a[2] as f64,
        ];
        let cx = ab[1] * ac[2] - ab[2] * ac[1];
        let cy = ab[2] * ac[0] - ab[0] * ac[2];
        let cz = ab[0] * ac[1] - ab[1] * ac[0];
        if cx * cx + cy * cy + cz * cz <= 1e-24 {
            degen_geo += 1;
            continue;
        }
        let ua = [uv0[i0][0] as f64, uv0[i0][1] as f64];
        let ub = [uv0[i1][0] as f64, uv0[i1][1] as f64];
        let uc = [uv0[i2][0] as f64, uv0[i2][1] as f64];
        if orient2d(ua, ub, uc).abs() <= 1e-12 {
            degen_uv0 += 1;
        }
    }
    if degen_geo > 0 {
        push_err(
            diags,
            "GEOM_DEGENERATE_TRI",
            format!("{mname}: {degen_geo} degenerate/zero-area triangles"),
        );
    }
    if degen_uv0 > 0 {
        push_policy(
            diags,
            opts.strict,
            "UV0_DEGENERATE",
            format!("{mname}: {degen_uv0} triangles have zero UV0 area"),
        );
    }
}

fn check_render_degenerate_tris_m(
    mname: &str,
    pos: &[[f32; 3]],
    inds: &[u32],
    diags: &mut Vec<Diagnostic>,
) {
    let mut degen_geo = 0usize;
    for tri in inds.chunks_exact(3) {
        let i0 = tri[0] as usize;
        let i1 = tri[1] as usize;
        let i2 = tri[2] as usize;
        if i0 == i1 || i1 == i2 || i2 == i0 || i0 >= pos.len() || i1 >= pos.len() || i2 >= pos.len()
        {
            degen_geo += 1;
            continue;
        }
        let a = pos[i0];
        let b = pos[i1];
        let c = pos[i2];
        let ab = [
            b[0] as f64 - a[0] as f64,
            b[1] as f64 - a[1] as f64,
            b[2] as f64 - a[2] as f64,
        ];
        let ac = [
            c[0] as f64 - a[0] as f64,
            c[1] as f64 - a[1] as f64,
            c[2] as f64 - a[2] as f64,
        ];
        let cx = ab[1] * ac[2] - ab[2] * ac[1];
        let cy = ab[2] * ac[0] - ab[0] * ac[2];
        let cz = ab[0] * ac[1] - ab[1] * ac[0];
        if cx * cx + cy * cy + cz * cz <= 1e-24 {
            degen_geo += 1;
        }
    }
    if degen_geo > 0 {
        push_err(
            diags,
            "GEOM_DEGENERATE_TRI",
            format!("{mname}: {degen_geo} degenerate/zero-area triangles"),
        );
    }
}

/// Check closedness, consistent winding, and positive outward volume across all primitives of a
/// render mesh (positions in meters, welded by quantized position). Allows valid non-boolean
/// merging of touching closed shells (`fwd == bwd >= 1` parallel incidence multiplicity).
pub(crate) fn check_render_mesh_topology_m(
    mname: &str,
    prims: &[(&[[f32; 3]], &[u32])],
    diags: &mut Vec<Diagnostic>,
) {
    let mut key_to_id: BTreeMap<[u32; 3], usize> = BTreeMap::new();
    let mut welded_pos: Vec<[f64; 3]> = Vec::new();
    let mut prim_vids: Vec<Vec<usize>> = Vec::with_capacity(prims.len());
    let mut total_tris = 0usize;
    let mut origin: Option<[f64; 3]> = None;

    for &(pos, inds) in prims {
        total_tris += inds.len() / 3;
        let mut vids = Vec::with_capacity(pos.len());
        for p in pos {
            if !p[0].is_finite() || !p[1].is_finite() || !p[2].is_finite() {
                return;
            }
            if origin.is_none() {
                origin = Some([p[0] as f64, p[1] as f64, p[2] as f64]);
            }
            let next = key_to_id.len();
            let id = *key_to_id.entry(position_key(*p)).or_insert_with(|| {
                welded_pos.push([p[0] as f64, p[1] as f64, p[2] as f64]);
                next
            });
            vids.push(id);
        }
        prim_vids.push(vids);
    }
    let Some(o) = origin else {
        return;
    };
    if total_tris == 0 {
        return;
    }

    let nv = welded_pos.len();
    let mut parent: Vec<usize> = (0..nv).collect();
    fn uf_find(p: &mut [usize], mut x: usize) -> usize {
        while p[x] != x {
            p[x] = p[p[x]];
            x = p[x];
        }
        x
    }
    fn uf_union(p: &mut [usize], a: usize, b: usize) {
        let ra = uf_find(p, a);
        let rb = uf_find(p, b);
        if ra != rb {
            p[rb] = ra;
        }
    }

    let mut edge_counts: BTreeMap<(usize, usize), (usize, usize)> = BTreeMap::new();
    let mut tri_entries: Vec<([usize; 3], f64)> = Vec::with_capacity(total_tris);
    let mut total_vol6 = 0.0f64;

    for (&(pos, inds), vids) in prims.iter().zip(prim_vids.iter()) {
        for tri in inds.chunks_exact(3) {
            let i0 = tri[0] as usize;
            let i1 = tri[1] as usize;
            let i2 = tri[2] as usize;
            if i0 >= pos.len() || i1 >= pos.len() || i2 >= pos.len() {
                return;
            }
            let w0 = vids[i0];
            let w1 = vids[i1];
            let w2 = vids[i2];
            uf_union(&mut parent, w0, w1);
            uf_union(&mut parent, w1, w2);
            for (u, v) in [(w0, w1), (w1, w2), (w2, w0)] {
                if u == v {
                    continue;
                }
                let (lo, hi, is_fwd) = if u < v { (u, v, true) } else { (v, u, false) };
                let entry = edge_counts.entry((lo, hi)).or_insert((0, 0));
                if is_fwd {
                    entry.0 += 1;
                } else {
                    entry.1 += 1;
                }
            }
            let a = pos[i0];
            let b = pos[i1];
            let c = pos[i2];
            let ax = a[0] as f64 - o[0];
            let ay = a[1] as f64 - o[1];
            let az = a[2] as f64 - o[2];
            let bx = b[0] as f64 - o[0];
            let by = b[1] as f64 - o[1];
            let bz = b[2] as f64 - o[2];
            let cx = c[0] as f64 - o[0];
            let cy = c[1] as f64 - o[1];
            let cz = c[2] as f64 - o[2];
            let dv6 =
                ax * (by * cz - bz * cy) + ay * (bz * cx - bx * cz) + az * (bx * cy - by * cx);
            total_vol6 += dv6;
            tri_entries.push(([w0, w1, w2], dv6));
        }
    }

    let mut boundary_edges = 0usize;
    let mut winding_edges = 0usize;
    for &(fwd, bwd) in edge_counts.values() {
        if fwd + bwd == 1 {
            boundary_edges += 1;
        } else if fwd != bwd {
            winding_edges += 1;
        }
    }

    if boundary_edges > 0 {
        push_err(
            diags,
            "RENDER_NOT_CLOSED",
            format!("{mname}: render mesh has {boundary_edges} open boundary edge(s)"),
        );
    }
    if winding_edges > 0 {
        push_err(
            diags,
            "RENDER_WINDING",
            format!("{mname}: render mesh has {winding_edges} edge(s) with inconsistent winding"),
        );
    }

    if boundary_edges != 0 || winding_edges != 0 {
        return;
    }
    if total_vol6 <= 1e-15 {
        push_err(
            diags,
            "RENDER_WINDING",
            format!("{mname}: render mesh has inward or zero signed volume"),
        );
        return;
    }

    let mut shells: BTreeMap<usize, RenderShell> = BTreeMap::new();
    for (tri, volume6) in tri_entries {
        let root = uf_find(&mut parent, tri[0]);
        let shell = shells.entry(root).or_default();
        shell.triangles.push(tri);
        shell.volume6 += volume6;
        for index in tri {
            let pt = Vec3::from_array(welded_pos[index]);
            shell.bounds.include(pt);
        }
    }
    let vertices: Vec<_> = welded_pos.into_iter().map(Vec3::from_array).collect();
    let mut budget = 5_000_000usize;
    for shell in shells.values().filter(|shell| shell.volume6 <= 1e-15) {
        let result = if shell.volume6 < -1e-15 {
            find_parent_shell(shell, shells.values(), &vertices, &mut budget)
        } else {
            Ok(None)
        };
        match result {
            Ok(Some(parent)) if parent.volume6 > 1e-15 => {}
            Ok(_) => {
                push_err(
                    diags,
                    "RENDER_WINDING",
                    format!("{mname}: render mesh contains an inward-wound or zero-volume exterior shell"),
                );
                break;
            }
            Err(()) => {
                push_err(
                    diags,
                    "RENDER_CONTAINMENT_UNVERIFIED",
                    format!(
                        "{mname}: could not verify render shell containment within the work budget"
                    ),
                );
                break;
            }
        }
    }
}

struct RenderShell {
    bounds: Aabb,
    volume6: f64,
    triangles: Vec<[usize; 3]>,
}

impl Default for RenderShell {
    fn default() -> Self {
        Self {
            bounds: Aabb::empty(),
            volume6: 0.0,
            triangles: Vec::new(),
        }
    }
}

fn find_parent_shell<'a>(
    inner: &RenderShell,
    shells: impl Iterator<Item = &'a RenderShell>,
    vertices: &[Vec3],
    budget: &mut usize,
) -> Result<Option<&'a RenderShell>, ()> {
    let mut parents = Vec::new();
    for outer in shells {
        *budget = budget.checked_sub(1).ok_or(())?;
        if outer.volume6.abs() > inner.volume6.abs()
            && outer.bounds.min.min(inner.bounds.min) == outer.bounds.min
            && outer.bounds.max.max(inner.bounds.max) == outer.bounds.max
        {
            parents.push(outer);
        }
    }
    parents.sort_by(|a, b| a.volume6.abs().total_cmp(&b.volume6.abs()));
    let point = vertices[inner.triangles[0][0]];
    for outer in parents {
        *budget = budget
            .checked_sub(outer.triangles.len() + inner.triangles.len())
            .ok_or(())?;
        // A closed shell subtends 4π steradians around an interior point.
        // Checking boundary intersection separately also rejects a shell that
        // starts inside but crosses a concave wall.
        let angle: f64 = outer
            .triangles
            .iter()
            .map(|&tri| {
                let [a, b, c] = tri.map(|index| vertices[index] - point);
                let denominator = a.len() * b.len() * c.len()
                    + a.dot(b) * c.len()
                    + b.dot(c) * a.len()
                    + c.dot(a) * b.len();
                2.0 * a.dot(b.cross(c)).atan2(denominator)
            })
            .sum();
        if angle.abs() <= 2.0 * std::f64::consts::PI {
            continue;
        }
        let mut mesh = PolyMesh::new();
        let mut remap = BTreeMap::new();
        for tri in inner.triangles.iter().chain(&outer.triangles) {
            let ids = tri.map(|index| {
                *remap
                    .entry(index)
                    .or_insert_with(|| mesh.add_vert(vertices[index]))
            });
            mesh.add_face(Vec::from(ids), 0, None);
        }
        // The core checks boundary crossings for either winding. Here the
        // inner shell is inward, so its solid-overlap shortcut does not apply.
        match check_overlapping_components(&mesh) {
            OverlapCheck::Clear => return Ok(Some(outer)),
            OverlapCheck::Overlap => return Ok(None),
            OverlapCheck::Unverified => return Err(()),
        }
    }
    Ok(None)
}

fn is_grid_aligned(val_cm: f32, grid_cm: f32) -> bool {
    let steps = (val_cm / grid_cm).round();
    (val_cm - steps * grid_cm).abs() <= 0.1
}

/// Check physical extent (`[1 cm, 100 m]`) and optional horizontal modular grid alignment.
/// `horiz_min_cm` and `horiz_size_cm` are the 2 horizontal ground-plane axes in cm.
fn check_extent_and_grid_cm(
    label: &str,
    size_cm: [f32; 3],
    horiz_min_cm: [f32; 2],
    horiz_size_cm: [f32; 2],
    opts: &VerifyOptions,
    diags: &mut Vec<Diagnostic>,
) {
    let max_dim = size_cm[0].max(size_cm[1]).max(size_cm[2]);
    if max_dim.is_finite() && (max_dim < 1.0 || max_dim > 10_000.0) {
        push_policy(
            diags,
            opts.strict,
            "EXTENT_SUSPICIOUS",
            format!("{label}: max dimension {max_dim:.2} cm outside [1 cm, 100 m]"),
        );
    }
    if let Some(grid) = opts.grid_cm {
        if grid.is_finite() && grid > 0.0 {
            let aligned = is_grid_aligned(horiz_min_cm[0], grid)
                && is_grid_aligned(horiz_min_cm[1], grid)
                && is_grid_aligned(horiz_size_cm[0], grid)
                && is_grid_aligned(horiz_size_cm[1], grid);
            if !aligned {
                push_policy(
                    diags,
                    opts.strict,
                    "GRID_SNAP_MISMATCH",
                    format!(
                        "{label}: horizontal bounds min=({:.2}, {:.2})cm size=({:.2}, {:.2})cm not snapped to {grid} cm grid",
                        horiz_min_cm[0], horiz_min_cm[1], horiz_size_cm[0], horiz_size_cm[1]
                    ),
                );
            }
        }
    }
}

fn check_studio_budgets(
    mat_count: usize,
    colliders: usize,
    render_tris: usize,
    opts: &VerifyOptions,
    diags: &mut Vec<Diagnostic>,
) {
    if opts.require_collision && colliders == 0 {
        push_err(
            diags,
            "MISSING_COLLISION",
            "collision required by policy, but asset contains no valid colliders",
        );
    }
    if colliders > opts.max_hulls {
        push_err(
            diags,
            "CHAOS_HULL_COUNT",
            format!(
                "{} collision hulls > {} max_hulls",
                colliders, opts.max_hulls
            ),
        );
    }
    if mat_count > opts.max_materials {
        push_policy(
            diags,
            opts.strict,
            "MATERIAL_BUDGET",
            format!(
                "{mat_count} material slots > {} max_materials",
                opts.max_materials
            ),
        );
    }
    if opts.profile == Some(ExportProfile::Mobile) {
        if mat_count > 2 {
            push_policy(
                diags,
                opts.strict,
                "MOBILE_MATERIAL_BUDGET",
                format!("Mobile profile recommends <= 2 material slots (got {mat_count})"),
            );
        }
        if colliders > 8 {
            push_policy(
                diags,
                opts.strict,
                "MOBILE_HULL_BUDGET",
                format!("Mobile profile recommends <= 8 collision hulls (got {colliders})"),
            );
        }
        if render_tris > 10_000 {
            push_policy(
                diags,
                opts.strict,
                "MOBILE_TRI_BUDGET",
                format!("Mobile profile recommends <= 10,000 triangles (got {render_tris})"),
            );
        }
    }
}

// ============================================================================
// GLB 2.0 Independent Parser & Verifier
// ============================================================================

fn read_u32_le(bytes: &[u8], off: usize) -> Result<u32, String> {
    off.checked_add(4)
        .and_then(|end| bytes.get(off..end))
        .map(|s| u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
        .ok_or_else(|| format!("EOF reading u32 at {off}"))
}

fn read_f32_le(bytes: &[u8], off: usize) -> Result<f32, String> {
    off.checked_add(4)
        .and_then(|end| bytes.get(off..end))
        .map(|s| f32::from_le_bytes([s[0], s[1], s[2], s[3]]))
        .ok_or_else(|| format!("EOF reading f32 at {off}"))
}

fn finite_values<const N: usize>(value: &Value) -> Option<[f64; N]> {
    let values = value.as_array()?;
    if values.len() != N {
        return None;
    }
    let mut result = [0.0; N];
    for (component, value) in result.iter_mut().zip(values) {
        *component = value.as_f64().filter(|f| f.is_finite())?;
    }
    Some(result)
}

fn check_glb_node_transform(
    idx: usize,
    node: &Value,
    is_root_mesh: bool,
    diags: &mut Vec<Diagnostic>,
) {
    if let Some(value) = node.get("scale") {
        match finite_values::<3>(value) {
            None => push_err(
                diags,
                "GLB_BAD_TRANSFORM",
                format!("node {idx}: invalid scale"),
            ),
            Some(scale) if scale.iter().any(|s| (s - 1.0).abs() > 1e-4) => push_err(
                diags,
                "GLB_NON_IDENTITY_SCALE",
                format!("node {idx}: non-identity scale {scale:?}"),
            ),
            Some(_) => {}
        }
    }
    if let Some(value) = node.get("translation") {
        match finite_values::<3>(value) {
            None => push_err(
                diags,
                "GLB_BAD_TRANSFORM",
                format!("node {idx}: invalid translation"),
            ),
            Some(t) if is_root_mesh && t.iter().any(|value| value.abs() > 1e-4) => push_err(
                diags,
                "GLB_ROOT_TRANSFORM",
                format!(
                    "root mesh node {idx} must bake pivot into vertices (non-zero translation)"
                ),
            ),
            Some(_) => {}
        }
    }
    if let Some(value) = node.get("rotation") {
        if let Some(rotation) = finite_values::<4>(value) {
            let qlen = rotation.iter().map(|v| v * v).sum::<f64>().sqrt();
            if (qlen - 1.0).abs() > 1e-3 {
                push_err(
                    diags,
                    "GLB_BAD_TRANSFORM",
                    format!("node {idx}: non-unit rotation quaternion (len={qlen:.5})"),
                );
            } else if is_root_mesh && rotation[..3].iter().any(|v| v.abs() > 1e-4) {
                push_err(
                    diags,
                    "GLB_ROOT_TRANSFORM",
                    format!("root mesh node {idx} has a non-identity rotation"),
                );
            }
        } else {
            push_err(
                diags,
                "GLB_BAD_TRANSFORM",
                format!("node {idx}: invalid rotation"),
            );
        }
    }
    if let Some(value) = node.get("matrix") {
        let Some(matrix) = finite_values::<16>(value) else {
            push_err(
                diags,
                "GLB_BAD_TRANSFORM",
                format!("node {idx}: invalid matrix"),
            );
            return;
        };
        if ["translation", "rotation", "scale"]
            .iter()
            .any(|key| node.get(key).is_some())
        {
            push_err(
                diags,
                "GLB_BAD_TRANSFORM",
                format!("node {idx}: matrix and TRS are mutually exclusive"),
            );
        }
        for column in matrix.chunks_exact(4).take(3) {
            let len = column[..3].iter().map(|v| v * v).sum::<f64>().sqrt();
            if (len - 1.0).abs() > 1e-3 {
                push_err(
                    diags,
                    "GLB_NON_IDENTITY_SCALE",
                    format!("node {idx}: matrix has non-unit scale {len:.4}"),
                );
                break;
            }
        }
        if is_root_mesh
            && matrix.iter().enumerate().any(|(i, &v)| {
                let expected = if i % 5 == 0 { 1.0 } else { 0.0 };
                (v - expected).abs() > 1e-4
            })
        {
            push_err(
                diags,
                "GLB_ROOT_TRANSFORM",
                format!("root mesh node {idx} has a non-identity matrix"),
            );
        }
    }
}

pub fn verify_glb_bytes(bytes: &[u8]) -> VerifyReport {
    verify_glb_with_options(bytes, &VerifyOptions::default())
}

pub fn verify_glb_with_options(bytes: &[u8], opts: &VerifyOptions) -> VerifyReport {
    let mut diags = Vec::new();
    let mut render_tris = 0usize;
    let mut colliders = 0usize;

    if bytes.len() < 20 {
        push_err(&mut diags, "GLB_TOO_SMALL", "file smaller than 20 bytes");
        return VerifyReport {
            ok: false,
            format: "glb".into(),
            meshes: 0,
            render_tris: 0,
            colliders: 0,
            diagnostics: diags,
        };
    }

    let magic = read_u32_le(bytes, 0).unwrap_or(0);
    let version = read_u32_le(bytes, 4).unwrap_or(0);
    let total_len = read_u32_le(bytes, 8).unwrap_or(0) as usize;
    if magic != 0x46546C67 {
        push_err(&mut diags, "GLB_BAD_MAGIC", "header magic is not glTF");
    }
    if version != 2 {
        push_err(
            &mut diags,
            "GLB_BAD_VERSION",
            format!("expected version 2, got {version}"),
        );
    }
    if total_len != bytes.len() {
        push_err(
            &mut diags,
            "GLB_LEN_MISMATCH",
            format!("header length {total_len} != actual {}", bytes.len()),
        );
    }

    let json_len = read_u32_le(bytes, 12).unwrap_or(0) as usize;
    let json_type = read_u32_le(bytes, 16).unwrap_or(0);
    if json_type != 0x4E4F534A {
        push_err(&mut diags, "GLB_BAD_JSON_CHUNK", "chunk 0 is not JSON");
    }
    if (json_len & 3) != 0 {
        push_err(
            &mut diags,
            "GLB_JSON_UNALIGNED",
            "JSON chunk length not 4-byte aligned",
        );
    }
    let json_end = 20usize.saturating_add(json_len);
    if json_end.saturating_add(8) > bytes.len() {
        push_err(&mut diags, "GLB_TRUNCATED", "missing BIN chunk header");
        return VerifyReport {
            ok: false,
            format: "glb".into(),
            meshes: 0,
            render_tris: 0,
            colliders: 0,
            diagnostics: diags,
        };
    }
    let json_val: Value = match serde_json::from_slice(&bytes[20..json_end]) {
        Ok(v) => v,
        Err(e) => {
            push_err(&mut diags, "GLB_INVALID_JSON", format!("{e}"));
            return VerifyReport {
                ok: false,
                format: "glb".into(),
                meshes: 0,
                render_tris: 0,
                colliders: 0,
                diagnostics: diags,
            };
        }
    };

    let bin_len = read_u32_le(bytes, json_end).unwrap_or(0) as usize;
    let bin_type = read_u32_le(bytes, json_end + 4).unwrap_or(0);
    if bin_type != 0x004E4942 {
        push_err(&mut diags, "GLB_BAD_BIN_CHUNK", "chunk 1 is not BIN");
    }
    if (bin_len & 3) != 0 {
        push_err(
            &mut diags,
            "GLB_BIN_UNALIGNED",
            "BIN chunk length not 4-byte aligned",
        );
    }
    let bin_start = json_end + 8;
    if bin_start.saturating_add(bin_len) != bytes.len() {
        push_err(
            &mut diags,
            "GLB_BIN_LEN_MISMATCH",
            "BIN chunk length does not reach EOF",
        );
    }
    let bin = bytes
        .get(bin_start..bytes.len().min(bin_start.saturating_add(bin_len)))
        .unwrap_or(&[]);

    // Validate glTF 2.0 asset header & buffer declaration
    if json_val
        .get("asset")
        .and_then(|a| a.get("version"))
        .and_then(|v| v.as_str())
        != Some("2.0")
    {
        push_err(
            &mut diags,
            "GLB_ASSET_VERSION",
            "asset.version must be \"2.0\"",
        );
    }
    let buffers = json_val
        .get("buffers")
        .and_then(|v| v.as_array())
        .cloned()
        .unwrap_or_default();
    if buffers.is_empty() {
        push_err(&mut diags, "GLB_NO_BUFFER", "missing GLB buffer[0]");
    } else {
        match buffers[0].get("byteLength").and_then(|v| v.as_u64()) {
            Some(bl) => match usize::try_from(bl) {
                Ok(buf_len) if buf_len > 0 && buf_len <= bin.len() => {}
                _ => push_err(
                    &mut diags,
                    "GLB_BUFFER_OOB",
                    format!(
                        "buffers[0].byteLength ({bl}) invalid or exceeds BIN chunk ({})",
                        bin.len()
                    ),
                ),
            },
            None => push_err(
                &mut diags,
                "GLB_BUFFER_OOB",
                "buffers[0].byteLength missing or invalid",
            ),
        }
        if buffers[0].get("uri").is_some() {
            push_err(
                &mut diags,
                "GLB_EXTERNAL_URI",
                "GLB buffer[0] must not specify external uri",
            );
        }
    }

    let bvs = json_val
        .get("bufferViews")
        .and_then(|v| v.as_array())
        .cloned()
        .unwrap_or_default();
    let accs = json_val
        .get("accessors")
        .and_then(|v| v.as_array())
        .cloned()
        .unwrap_or_default();
    let meshes = json_val
        .get("meshes")
        .and_then(|v| v.as_array())
        .cloned()
        .unwrap_or_default();
    let nodes = json_val
        .get("nodes")
        .and_then(|v| v.as_array())
        .cloned()
        .unwrap_or_default();
    let scenes = json_val
        .get("scenes")
        .and_then(|v| v.as_array())
        .cloned()
        .unwrap_or_default();
    let mats = json_val
        .get("materials")
        .and_then(|v| v.as_array())
        .cloned()
        .unwrap_or_default();
    let meshes_cnt = meshes.len();

    if meshes_cnt == 0 {
        push_err(&mut diags, "GLB_NO_MESHES", "no meshes found in GLB");
    }

    // Validate scene graph & node transforms (portable scene/collision structure)
    let mut reachable_meshes: BTreeSet<usize> = BTreeSet::new();
    let mut render_mesh_name: Option<String> = None;
    if !nodes.is_empty() {
        let scene_idx_opt = match json_val.get("scene") {
            None => Some(0usize),
            Some(v) => v.as_u64().and_then(|u| usize::try_from(u).ok()),
        };
        match scene_idx_opt {
            Some(scene_idx) if scene_idx < scenes.len() => {
                if let Some(root_list) = scenes[scene_idx].get("nodes").and_then(|v| v.as_array()) {
                    let mut visited: BTreeSet<usize> = BTreeSet::new();
                    let mut stack: Vec<usize> = Vec::new();
                    for rn in root_list {
                        match rn.as_u64().and_then(|u| usize::try_from(u).ok()) {
                            Some(ni) if ni < nodes.len() => stack.push(ni),
                            Some(ni) => push_err(
                                &mut diags,
                                "GLB_BAD_NODE",
                                format!("scene references OOB node {ni}"),
                            ),
                            None => push_err(
                                &mut diags,
                                "GLB_BAD_NODE",
                                "scene.nodes contains non-integer node index",
                            ),
                        }
                    }
                    while let Some(ni) = stack.pop() {
                        if !visited.insert(ni) {
                            push_err(
                                &mut diags,
                                "GLB_NODE_CYCLE",
                                format!("node hierarchy cycle at node {ni}"),
                            );
                            continue;
                        }
                        let node = &nodes[ni];
                        let nname = node.get("name").and_then(|v| v.as_str()).unwrap_or("");
                        let mesh_idx_opt = match node.get("mesh") {
                            None => None,
                            Some(mv) => match mv.as_u64().and_then(|u| usize::try_from(u).ok()) {
                                Some(mi) => Some(mi),
                                None => {
                                    push_err(
                                        &mut diags,
                                        "GLB_BAD_MESH_REF",
                                        format!("node {ni} has invalid mesh reference"),
                                    );
                                    None
                                }
                            },
                        };
                        let is_col_node = nname.starts_with("UBX_")
                            || nname.starts_with("UCX_")
                            || nname.starts_with("UCP_")
                            || nname.starts_with("USP_");
                        let is_socket_node = nname.starts_with("SOCKET_");
                        if is_socket_node && node.get("mesh").is_some() {
                            push_err(
                                &mut diags,
                                "GLB_SOCKET_HAS_MESH",
                                format!("socket node {nname} must not attach a mesh"),
                            );
                        }
                        if let Some(mi) = mesh_idx_opt {
                            if mi >= meshes_cnt {
                                push_err(
                                    &mut diags,
                                    "GLB_BAD_MESH_REF",
                                    format!("node {ni} references OOB mesh {mi}"),
                                );
                            } else {
                                reachable_meshes.insert(mi);
                                if !is_col_node && render_mesh_name.is_none() {
                                    let mname = meshes[mi]
                                        .get("name")
                                        .and_then(|v| v.as_str())
                                        .unwrap_or(nname);
                                    if !mname.is_empty() {
                                        render_mesh_name = Some(mname.to_string());
                                    }
                                }
                            }
                        }
                        check_glb_node_transform(
                            ni,
                            node,
                            mesh_idx_opt.is_some() && !is_col_node,
                            &mut diags,
                        );
                        if let Some(ch_val) = node.get("children") {
                            if let Some(ch) = ch_val.as_array() {
                                for c in ch {
                                    match c.as_u64().and_then(|u| usize::try_from(u).ok()) {
                                        Some(ci) if ci < nodes.len() => stack.push(ci),
                                        Some(ci) => push_err(
                                            &mut diags,
                                            "GLB_BAD_NODE",
                                            format!("node {ni} references OOB child {ci}"),
                                        ),
                                        None => push_err(
                                            &mut diags,
                                            "GLB_BAD_NODE",
                                            format!(
                                                "node {ni} children contains non-integer index"
                                            ),
                                        ),
                                    }
                                }
                            } else {
                                push_err(
                                    &mut diags,
                                    "GLB_BAD_NODE",
                                    format!("node {ni} children must be an array"),
                                );
                            }
                        }
                    }
                } else {
                    push_err(
                        &mut diags,
                        "GLB_BAD_SCENE",
                        "default scene missing nodes array",
                    );
                }
            }
            _ => {
                push_err(
                    &mut diags,
                    "GLB_BAD_SCENE",
                    "missing or out-of-bounds default scene",
                );
            }
        }
    }

    // Validate materials (factors, alphaMode consistency)
    let mut mat_translucent = vec![false; mats.len()];
    for (mi, mat) in mats.iter().enumerate() {
        let mname = mat.get("name").and_then(|v| v.as_str()).unwrap_or("");
        let alpha_mode = mat
            .get("alphaMode")
            .and_then(|v| v.as_str())
            .unwrap_or("OPAQUE");
        if !matches!(alpha_mode, "OPAQUE" | "MASK" | "BLEND") {
            push_err(
                &mut diags,
                "GLB_BAD_MATERIAL",
                format!("material {mi} ({mname}): invalid alphaMode '{alpha_mode}'"),
            );
        }
        if let Some(pbr) = mat.get("pbrMetallicRoughness") {
            if let Some(bcf) = pbr.get("baseColorFactor").and_then(|v| v.as_array()) {
                if bcf.len() != 4
                    || bcf.iter().any(|x| {
                        !x.as_f64()
                            .is_some_and(|f| f.is_finite() && (0.0..=1.0).contains(&f))
                    })
                {
                    push_err(
                        &mut diags,
                        "GLB_BAD_MATERIAL",
                        format!("material {mi} ({mname}): baseColorFactor out of [0,1]"),
                    );
                } else {
                    let alpha = bcf[3].as_f64().unwrap_or(1.0);
                    if alpha < 1.0 {
                        mat_translucent[mi] = true;
                        if alpha_mode == "OPAQUE" {
                            push_err(
                                &mut diags,
                                "GLB_ALPHA_MODE_MISMATCH",
                                format!("material {mi} ({mname}): alpha={alpha:.3} < 1.0 requires alphaMode \"BLEND\" or \"MASK\""),
                            );
                        }
                    }
                }
            }
            for factor in ["metallicFactor", "roughnessFactor"] {
                if let Some(val) = pbr.get(factor) {
                    if !val
                        .as_f64()
                        .is_some_and(|f| f.is_finite() && (0.0..=1.0).contains(&f))
                    {
                        push_err(
                            &mut diags,
                            "GLB_BAD_MATERIAL",
                            format!("material {mi} ({mname}): {factor} out of [0,1]"),
                        );
                    }
                }
            }
        }
        if let Some(trans) = mat
            .get("extensions")
            .and_then(|e| e.get("KHR_materials_transmission"))
            .and_then(|t| t.get("transmissionFactor"))
            .and_then(|v| v.as_f64())
        {
            if trans.is_finite() && trans > 0.0 {
                mat_translucent[mi] = true;
            }
        }
        if alpha_mode == "BLEND" {
            mat_translucent[mi] = true;
        }
    }

    for (i, bv) in bvs.iter().enumerate() {
        if let Some(buf_val) = bv.get("buffer") {
            if buf_val.as_u64() != Some(0) {
                push_err(
                    &mut diags,
                    "GLB_BV_OOB",
                    format!("bufferView {i} references non-zero buffer"),
                );
            }
        } else {
            push_err(
                &mut diags,
                "GLB_BV_OOB",
                format!("bufferView {i} missing buffer index"),
            );
        }
        let off = match bv.get("byteOffset") {
            None => Some(0usize),
            Some(v) => v.as_u64().and_then(|u| usize::try_from(u).ok()),
        };
        let blen = bv
            .get("byteLength")
            .and_then(|v| v.as_u64())
            .and_then(|u| usize::try_from(u).ok());
        match (off, blen) {
            (Some(off), Some(blen)) if blen > 0 => {
                if (off & 3) != 0 {
                    push_err(
                        &mut diags,
                        "GLB_BV_ALIGN",
                        format!("bufferView {i} offset {off} not 4-byte aligned"),
                    );
                }
                if off.checked_add(blen).is_none_or(|end| end > bin.len()) {
                    push_err(
                        &mut diags,
                        "GLB_BV_OOB",
                        format!("bufferView {i} exceeds BIN"),
                    );
                }
            }
            _ => {
                push_err(
                    &mut diags,
                    "GLB_BV_OOB",
                    format!("bufferView {i} has invalid byteOffset or byteLength"),
                );
            }
        }
    }

    let accessor_slice = |acc_idx: usize,
                          expected_type: Option<&str>,
                          expected_stride: Option<usize>|
     -> Result<(usize, usize, u64, bool), String> {
        let acc = accs.get(acc_idx).ok_or("bad accessor")?;
        if let Some(exp_t) = expected_type {
            let actual_t = acc.get("type").and_then(|v| v.as_str()).unwrap_or("");
            if actual_t != exp_t {
                return Err(format!(
                    "expected accessor type '{exp_t}', got '{actual_t}'"
                ));
            }
        }
        let bv_idx = usize::try_from(
            acc.get("bufferView")
                .and_then(|v| v.as_u64())
                .ok_or("no bv")?,
        )
        .map_err(|_| "bufferView index overflow")?;
        let bv = bvs.get(bv_idx).ok_or("bad bufferView")?;
        if bv.get("buffer").and_then(|v| v.as_u64()) != Some(0) {
            return Err("bufferView references invalid buffer".into());
        }
        let cnt = usize::try_from(
            acc.get("count")
                .and_then(|v| v.as_u64())
                .ok_or("no count")?,
        )
        .map_err(|_| "count overflow")?;
        if cnt == 0 {
            return Err("accessor count must be > 0".into());
        }
        let ctype = acc
            .get("componentType")
            .and_then(|v| v.as_u64())
            .unwrap_or(0);
        let normalized = acc
            .get("normalized")
            .and_then(|v| v.as_bool())
            .unwrap_or(false);
        if normalized && (ctype == 5126 || expected_stride.is_none()) {
            return Err("normalized=true is invalid for FLOAT or index accessor".into());
        }
        let elem_bytes = match expected_stride {
            Some(s) => s,
            None => match ctype {
                5121 => 1,
                5123 => 2,
                5125 => 4,
                _ => return Err(format!("unsupported index componentType {ctype}")),
            },
        };
        let comp_align = match ctype {
            5121 => 1usize,
            5123 => 2usize,
            5125 | 5126 => 4usize,
            _ => 1usize,
        };
        if let Some(stride_val) = bv.get("byteStride") {
            let Some(bv_stride) = stride_val.as_u64() else {
                return Err("invalid bufferView byteStride".into());
            };
            if bv_stride != elem_bytes as u64 {
                return Err(format!(
                    "unsupported non-tight bufferView byteStride {bv_stride} (expected {elem_bytes})"
                ));
            }
        }
        let bv_off = match bv.get("byteOffset") {
            None => 0usize,
            Some(v) => usize::try_from(v.as_u64().ok_or("invalid bufferView byteOffset")?)
                .map_err(|_| "bufferView offset overflow")?,
        };
        let acc_off = match acc.get("byteOffset") {
            None => 0usize,
            Some(v) => usize::try_from(v.as_u64().ok_or("invalid accessor byteOffset")?)
                .map_err(|_| "accessor offset overflow")?,
        };
        let blen = usize::try_from(
            bv.get("byteLength")
                .and_then(|v| v.as_u64())
                .ok_or("invalid bufferView byteLength")?,
        )
        .map_err(|_| "byteLength overflow")?;
        if blen == 0 {
            return Err("bufferView byteLength must be > 0".into());
        }
        let need = cnt.checked_mul(elem_bytes).ok_or("byte size overflow")?;
        let bv_need = acc_off
            .checked_add(need)
            .ok_or("accessor offset+size overflow")?;
        let total_off = bv_off
            .checked_add(acc_off)
            .ok_or("combined offset overflow")?;
        let end = total_off
            .checked_add(need)
            .ok_or("bufferView end overflow")?;
        if acc_off % comp_align != 0 || total_off % comp_align != 0 {
            return Err("accessor byteOffset not aligned to component size".into());
        }
        if bv.get("target").and_then(|v| v.as_u64()) == Some(34962) && acc_off % 4 != 0 {
            return Err("vertex attribute accessor byteOffset not 4-byte aligned".into());
        }
        if bv_need > blen || end > bin.len() {
            return Err("accessor exceeds bufferView/BIN bounds".into());
        }
        Ok((total_off, cnt, ctype, normalized))
    };

    let read_vec2 = |acc_idx: usize| -> Result<Vec<[f32; 2]>, String> {
        let (off, cnt, ctype, _) = accessor_slice(acc_idx, Some("VEC2"), Some(8))?;
        if ctype != 5126 {
            return Err(format!("expected FLOAT (5126) for VEC2, got {ctype}"));
        }
        let mut out = Vec::with_capacity(cnt);
        for k in 0..cnt {
            let p = off + k * 8;
            out.push([read_f32_le(bin, p)?, read_f32_le(bin, p + 4)?]);
        }
        Ok(out)
    };

    let read_vec3 = |acc_idx: usize| -> Result<Vec<[f32; 3]>, String> {
        let (off, cnt, ctype, _) = accessor_slice(acc_idx, Some("VEC3"), Some(12))?;
        if ctype != 5126 {
            return Err(format!("expected FLOAT (5126) for VEC3, got {ctype}"));
        }
        let mut out = Vec::with_capacity(cnt);
        for k in 0..cnt {
            let p = off + k * 12;
            out.push([
                read_f32_le(bin, p)?,
                read_f32_le(bin, p + 4)?,
                read_f32_le(bin, p + 8)?,
            ]);
        }
        Ok(out)
    };

    let read_vec4 = |acc_idx: usize| -> Result<Vec<[f32; 4]>, String> {
        let (off, cnt, ctype, _) = accessor_slice(acc_idx, Some("VEC4"), Some(16))?;
        if ctype != 5126 {
            return Err(format!("expected FLOAT (5126) for VEC4, got {ctype}"));
        }
        let mut out = Vec::with_capacity(cnt);
        for k in 0..cnt {
            let p = off + k * 16;
            out.push([
                read_f32_le(bin, p)?,
                read_f32_le(bin, p + 4)?,
                read_f32_le(bin, p + 8)?,
                read_f32_le(bin, p + 12)?,
            ]);
        }
        Ok(out)
    };

    let read_color4 = |acc_idx: usize| -> Result<Vec<[f32; 4]>, String> {
        let acc = accs.get(acc_idx).ok_or("bad COLOR_0 accessor")?;
        let ctype = acc
            .get("componentType")
            .and_then(|v| v.as_u64())
            .unwrap_or(0);
        let stride = match ctype {
            5121 => 4,
            5123 => 8,
            5126 => 16,
            _ => return Err(format!("unsupported COLOR_0 componentType {ctype}")),
        };
        let (off, cnt, _, normalized) = accessor_slice(acc_idx, Some("VEC4"), Some(stride))?;
        if ctype != 5126 && !normalized {
            return Err("integer COLOR_0 must have normalized:true".into());
        }
        let mut out = Vec::with_capacity(cnt);
        for k in 0..cnt {
            let p = off + k * stride;
            match ctype {
                5121 => {
                    let s = bin.get(p..p + 4).ok_or("EOF color u8")?;
                    out.push([
                        s[0] as f32 / 255.0,
                        s[1] as f32 / 255.0,
                        s[2] as f32 / 255.0,
                        s[3] as f32 / 255.0,
                    ]);
                }
                5123 => {
                    let mut c = [0.0f32; 4];
                    for (j, slot) in c.iter_mut().enumerate() {
                        let s = bin.get(p + j * 2..p + j * 2 + 2).ok_or("EOF color u16")?;
                        *slot = u16::from_le_bytes([s[0], s[1]]) as f32 / 65535.0;
                    }
                    out.push(c);
                }
                5126 => {
                    out.push([
                        read_f32_le(bin, p)?,
                        read_f32_le(bin, p + 4)?,
                        read_f32_le(bin, p + 8)?,
                        read_f32_le(bin, p + 12)?,
                    ]);
                }
                _ => unreachable!(),
            }
        }
        Ok(out)
    };

    let read_idx = |acc_idx: usize| -> Result<(Vec<u32>, u64), String> {
        let (off, cnt, ctype, _) = accessor_slice(acc_idx, Some("SCALAR"), None)?;
        let mut out = Vec::with_capacity(cnt);
        for k in 0..cnt {
            match ctype {
                5121 => out.push(*bin.get(off + k).ok_or("EOF u8")? as u32),
                5123 => {
                    let p = off + k * 2;
                    let s = bin.get(p..p + 2).ok_or("EOF u16")?;
                    out.push(u16::from_le_bytes([s[0], s[1]]) as u32);
                }
                5125 => out.push(read_u32_le(bin, off + k * 4)?),
                _ => return Err(format!("unsupported index componentType {ctype}")),
            }
        }
        Ok((out, ctype))
    };

    let mut render_min = [f32::INFINITY; 3];
    let mut render_max = [f32::NEG_INFINITY; 3];
    let mut render_mesh_count = 0usize;
    let mut used_materials: BTreeSet<usize> = BTreeSet::new();

    for (mi, m) in meshes.iter().enumerate() {
        let mname = m.get("name").and_then(|v| v.as_str()).unwrap_or("");
        if !reachable_meshes.contains(&mi) {
            push_err(
                &mut diags,
                "GLB_ORPHAN_MESH",
                format!("{mname}: mesh {mi} is not referenced by any scene node"),
            );
        }
        let is_collider = mname.starts_with("UCX_")
            || mname.starts_with("UBX_")
            || mname.starts_with("UCP_")
            || mname.starts_with("USP_");
        if is_collider {
            colliders += 1;
            if let Some(ref rname) = render_mesh_name {
                let prefix = &mname[..4];
                let expected = format!("{prefix}{rname}_");
                if !mname.starts_with(&expected) {
                    push_policy(
                        &mut diags,
                        opts.strict,
                        "COLLIDER_NAME_MISMATCH",
                        format!(
                            "{mname}: expected prefix '{expected}*' to match render mesh '{rname}'"
                        ),
                    );
                }
            }
        } else {
            render_mesh_count += 1;
        }
        let prims = m
            .get("primitives")
            .and_then(|v| v.as_array())
            .cloned()
            .unwrap_or_default();
        if prims.is_empty() {
            push_err(
                &mut diags,
                "GLB_EMPTY_MESH",
                format!("{mname}: mesh has no primitives"),
            );
            continue;
        }
        let mut mesh_uv1_pts: Vec<[f32; 2]> = Vec::new();
        let mut mesh_uv1_inds: Vec<u32> = Vec::new();
        let mut saw_uv1: Option<bool> = None;
        let mut saw_tan: Option<bool> = None;
        let mut render_prims_geom: Vec<(Vec<[f32; 3]>, Vec<u32>)> = Vec::new();
        let mut render_prims_ok = true;

        for prim in &prims {
            if let Some(mode_val) = prim.get("mode") {
                if mode_val.as_u64() != Some(4) {
                    push_err(
                        &mut diags,
                        "GLB_BAD_MODE",
                        format!("{mname}: primitive mode {mode_val} != 4 (TRIANGLES)"),
                    );
                    render_prims_ok = false;
                    continue;
                }
            }
            if is_collider {
                if prim.get("material").is_some() {
                    push_err(
                        &mut diags,
                        "GLB_COLLIDER_HAS_MATERIAL",
                        format!("{mname}: collider primitive must not bind a material"),
                    );
                }
            } else {
                match prim.get("material") {
                    Some(mat_val) => match mat_val.as_u64().and_then(|u| usize::try_from(u).ok()) {
                        Some(mat_idx) if mat_idx < mats.len() => {
                            used_materials.insert(mat_idx);
                            if opts.profile == Some(ExportProfile::Nanite)
                                && mat_translucent[mat_idx]
                            {
                                push_err(
                                    &mut diags,
                                    "NANITE_TRANSLUCENT",
                                    format!("{mname}: Nanite profile rejects translucent material slot {mat_idx}"),
                                );
                            }
                        }
                        Some(mat_idx) => {
                            push_err(
                                &mut diags,
                                "GLB_BAD_MATERIAL",
                                format!("{mname}: material index {mat_idx} >= {}", mats.len()),
                            );
                        }
                        None => {
                            push_err(
                                &mut diags,
                                "GLB_BAD_MATERIAL",
                                format!("{mname}: invalid material index"),
                            );
                        }
                    },
                    None if !mats.is_empty() => {
                        push_err(
                            &mut diags,
                            "GLB_MISSING_MATERIAL",
                            format!("{mname}: render primitive missing material binding"),
                        );
                    }
                    None => {}
                }
            }

            let Some(attrs) = prim.get("attributes").and_then(|v| v.as_object()) else {
                push_err(
                    &mut diags,
                    "GLB_BAD_ACCESSOR",
                    format!("{mname}: primitive missing attributes object"),
                );
                render_prims_ok = false;
                continue;
            };
            let pos_acc_res = attrs
                .get("POSITION")
                .and_then(|v| v.as_u64())
                .and_then(|u| usize::try_from(u).ok())
                .ok_or_else(|| "missing or invalid POSITION accessor".to_string());
            let idx_acc_res = prim
                .get("indices")
                .and_then(|v| v.as_u64())
                .and_then(|u| usize::try_from(u).ok())
                .ok_or_else(|| "missing or invalid indices accessor".to_string());

            let (pos_acc, pos_res) = match pos_acc_res {
                Ok(a) => (Some(a), read_vec3(a)),
                Err(e) => (None, Err(e)),
            };
            let idx_res = match idx_acc_res {
                Ok(a) => read_idx(a),
                Err(e) => Err(e),
            };

            match (pos_res, idx_res) {
                (Ok(pos), Ok((inds, ctype))) => {
                    if inds.len() % 3 != 0 {
                        push_err(
                            &mut diags,
                            "GLB_BAD_INDICES",
                            format!("{mname}: index count {} not multiple of 3", inds.len()),
                        );
                        render_prims_ok = false;
                        continue;
                    }
                    if !is_collider {
                        render_tris += inds.len() / 3;
                    }
                    let mut idx_oob = false;
                    let mut saw_restart = false;
                    for &ix in &inds {
                        if ctype == 5123 && ix == 0xFFFF && !saw_restart {
                            push_err(
                                &mut diags,
                                "GLB_PRIMITIVE_RESTART",
                                format!("{mname}: u16 index 0xFFFF forbidden"),
                            );
                            saw_restart = true;
                        }
                        if (ix as usize) >= pos.len() {
                            push_err(
                                &mut diags,
                                "GLB_IDX_OOB",
                                format!("{mname}: index {ix} >= {}", pos.len()),
                            );
                            idx_oob = true;
                            break;
                        }
                    }
                    let mut pos_finite = true;
                    for p in &pos {
                        if !p[0].is_finite() || !p[1].is_finite() || !p[2].is_finite() {
                            push_err(
                                &mut diags,
                                "GLB_NAN_POS",
                                format!("{mname}: non-finite position"),
                            );
                            pos_finite = false;
                            break;
                        }
                    }
                    if pos_finite && !is_collider {
                        for p in &pos {
                            for k in 0..3 {
                                render_min[k] = render_min[k].min(p[k]);
                                render_max[k] = render_max[k].max(p[k]);
                            }
                        }
                    }

                    // Verify required POSITION min/max bounds (glTF 2.0 §3.7.2.1)
                    if let Some(pa) = pos_acc {
                        match (
                            accs[pa].get("min").and_then(|v| v.as_array()),
                            accs[pa].get("max").and_then(|v| v.as_array()),
                        ) {
                            (Some(amin), Some(amax)) if amin.len() == 3 && amax.len() == 3 => {
                                if pos_finite {
                                    let (mn, mx) = aabb_f32(&pos);
                                    for k in 0..3 {
                                        let jm = amin[k].as_f64().unwrap_or(f64::NAN) as f32;
                                        let jx = amax[k].as_f64().unwrap_or(f64::NAN) as f32;
                                        if !jm.is_finite()
                                            || !jx.is_finite()
                                            || (jm - mn[k]).abs() > 1e-4
                                            || (jx - mx[k]).abs() > 1e-4
                                        {
                                            push_err(
                                                &mut diags,
                                                "GLB_BAD_BOUNDS",
                                                format!("{mname}: POSITION min/max mismatch"),
                                            );
                                            break;
                                        }
                                    }
                                }
                            }
                            _ => {
                                push_err(
                                    &mut diags,
                                    "GLB_MISSING_BOUNDS",
                                    format!("{mname}: POSITION accessor missing min/max"),
                                );
                            }
                        }
                    }

                    if idx_oob || !pos_finite {
                        render_prims_ok = false;
                        continue;
                    }

                    if is_collider {
                        verify_hull_geometry(mname, &pos, &inds, 1.0, opts, &mut diags);
                        continue;
                    }

                    // Render mesh attribute validation: NORMAL, TANGENT, TEXCOORD_0, TEXCOORD_1, COLOR_0
                    let nrm_vec = match attrs.get("NORMAL") {
                        Some(v) => match v.as_u64().and_then(|u| usize::try_from(u).ok()) {
                            Some(a) => match read_vec3(a) {
                                Ok(n) if n.len() == pos.len() => Some(n),
                                Ok(_) => {
                                    push_err(
                                        &mut diags,
                                        "GLB_ATTR_LEN_MISMATCH",
                                        format!("{mname}: NORMAL count != POSITION count"),
                                    );
                                    None
                                }
                                Err(e) => {
                                    push_err(
                                        &mut diags,
                                        "GLB_BAD_ACCESSOR",
                                        format!("{mname}: {e}"),
                                    );
                                    None
                                }
                            },
                            None => {
                                push_err(
                                    &mut diags,
                                    "GLB_BAD_ACCESSOR",
                                    format!("{mname}: invalid NORMAL accessor index"),
                                );
                                None
                            }
                        },
                        None => {
                            push_err(
                                &mut diags,
                                "GLB_NORMAL_MISSING",
                                format!("{mname}: render primitive missing NORMAL"),
                            );
                            None
                        }
                    };

                    let tan_present = attrs.contains_key("TANGENT");
                    if let Some(prev) = saw_tan {
                        if prev != tan_present {
                            push_err(
                                &mut diags,
                                "GLB_INCONSISTENT_ATTR",
                                format!("{mname}: inconsistent TANGENT presence across primitives"),
                            );
                        }
                    } else {
                        saw_tan = Some(tan_present);
                    }
                    if let Some(tan_val) = attrs.get("TANGENT") {
                        match tan_val.as_u64().and_then(|u| usize::try_from(u).ok()) {
                            Some(tan_acc) => match read_vec4(tan_acc) {
                                Ok(tans) if tans.len() != pos.len() => {
                                    push_err(
                                        &mut diags,
                                        "GLB_ATTR_LEN_MISMATCH",
                                        format!("{mname}: TANGENT count != POSITION count"),
                                    );
                                }
                                Ok(tans) => {
                                    if let Some(ref nrms) = nrm_vec {
                                        for (n, t) in nrms.iter().zip(tans.iter()) {
                                            let dot = n[0] * t[0] + n[1] * t[1] + n[2] * t[2];
                                            let tlen =
                                                (t[0] * t[0] + t[1] * t[1] + t[2] * t[2]).sqrt();
                                            if !dot.is_finite()
                                                || !tlen.is_finite()
                                                || !t[3].is_finite()
                                                || dot.abs() > 1e-3
                                                || (tlen - 1.0).abs() > 1e-3
                                                || (t[3].abs() - 1.0).abs() > 1e-3
                                            {
                                                push_err(
                                                    &mut diags,
                                                    "GLB_BAD_TANGENT",
                                                    format!("{mname}: invalid tangent frame (dot={dot}, len={tlen}, w={})", t[3]),
                                                );
                                                break;
                                            }
                                        }
                                    }
                                }
                                Err(e) => push_err(
                                    &mut diags,
                                    "GLB_BAD_ACCESSOR",
                                    format!("{mname}: {e}"),
                                ),
                            },
                            None => push_err(
                                &mut diags,
                                "GLB_BAD_ACCESSOR",
                                format!("{mname}: invalid TANGENT accessor index"),
                            ),
                        }
                    }

                    let uv0_vec = match attrs.get("TEXCOORD_0") {
                        Some(v) => match v.as_u64().and_then(|u| usize::try_from(u).ok()) {
                            Some(a) => match read_vec2(a) {
                                Ok(u) if u.len() == pos.len() => Some(u),
                                Ok(_) => {
                                    push_err(
                                        &mut diags,
                                        "GLB_ATTR_LEN_MISMATCH",
                                        format!("{mname}: TEXCOORD_0 count != POSITION count"),
                                    );
                                    None
                                }
                                Err(e) => {
                                    push_err(
                                        &mut diags,
                                        "GLB_BAD_ACCESSOR",
                                        format!("{mname}: {e}"),
                                    );
                                    None
                                }
                            },
                            None => {
                                push_err(
                                    &mut diags,
                                    "GLB_BAD_ACCESSOR",
                                    format!("{mname}: invalid TEXCOORD_0 accessor index"),
                                );
                                None
                            }
                        },
                        None => {
                            push_err(
                                &mut diags,
                                "GLB_UV0_MISSING",
                                format!("{mname}: render primitive missing TEXCOORD_0"),
                            );
                            None
                        }
                    };

                    if let (Some(nrms), Some(uv0s)) = (&nrm_vec, &uv0_vec) {
                        check_render_prim_geometry_m(
                            mname, &pos, &inds, nrms, uv0s, opts, &mut diags,
                        );
                    } else {
                        check_render_degenerate_tris_m(mname, &pos, &inds, &mut diags);
                    }

                    let uv1_present = attrs.contains_key("TEXCOORD_1");
                    if let Some(prev) = saw_uv1 {
                        if prev != uv1_present {
                            push_err(
                                &mut diags,
                                "GLB_INCONSISTENT_ATTR",
                                format!(
                                    "{mname}: inconsistent TEXCOORD_1 presence across primitives"
                                ),
                            );
                        }
                    } else {
                        saw_uv1 = Some(uv1_present);
                    }
                    if let Some(uv1_val) = attrs.get("TEXCOORD_1") {
                        match uv1_val.as_u64().and_then(|u| usize::try_from(u).ok()) {
                            Some(uv1_acc) => {
                                match read_vec2(uv1_acc) {
                                    Ok(uv1s) => {
                                        if uv1s.len() != pos.len() {
                                            push_err(&mut diags, "GLB_ATTR_LEN_MISMATCH", format!("{mname}: TEXCOORD_1 count {} != POSITION count {}", uv1s.len(), pos.len()));
                                        } else {
                                            let Some(base) = u32::try_from(mesh_uv1_pts.len()).ok()
                                            else {
                                                push_err(
                                                    &mut diags,
                                                    "GLB_BAD_ACCESSOR",
                                                    format!("{mname}: UV1 vertex count overflow"),
                                                );
                                                render_prims_ok = false;
                                                continue;
                                            };
                                            mesh_uv1_pts.extend(uv1s);
                                            for &ix in &inds {
                                                if let Some(shifted) = base.checked_add(ix) {
                                                    mesh_uv1_inds.push(shifted);
                                                }
                                            }
                                        }
                                    }
                                    Err(e) => push_err(
                                        &mut diags,
                                        "GLB_BAD_ACCESSOR",
                                        format!("{mname}: {e}"),
                                    ),
                                }
                            }
                            None => push_err(
                                &mut diags,
                                "GLB_BAD_ACCESSOR",
                                format!("{mname}: invalid TEXCOORD_1 accessor index"),
                            ),
                        }
                    }

                    // Tier 2 (isolatable): validate COLOR_0 if present
                    if let Some(col_val) = attrs.get("COLOR_0") {
                        match col_val.as_u64().and_then(|u| usize::try_from(u).ok()) {
                            Some(col_acc) => match read_color4(col_acc) {
                                Ok(cols) if cols.len() != pos.len() => {
                                    push_err(
                                        &mut diags,
                                        "GLB_ATTR_LEN_MISMATCH",
                                        format!("{mname}: COLOR_0 count != POSITION count"),
                                    );
                                }
                                Ok(cols) => {
                                    if cols.iter().any(|c| {
                                        c.iter()
                                            .any(|v| !v.is_finite() || *v < -1e-4 || *v > 1.0001)
                                    }) {
                                        push_err(
                                            &mut diags,
                                            "GLB_BAD_COLOR",
                                            format!("{mname}: COLOR_0 values out of [0,1]"),
                                        );
                                    }
                                }
                                Err(e) => push_err(
                                    &mut diags,
                                    "GLB_BAD_ACCESSOR",
                                    format!("{mname}: {e}"),
                                ),
                            },
                            None => push_err(
                                &mut diags,
                                "GLB_BAD_ACCESSOR",
                                format!("{mname}: invalid COLOR_0 accessor index"),
                            ),
                        }
                    }

                    render_prims_geom.push((pos, inds));
                }
                (Err(e), _) | (_, Err(e)) => {
                    render_prims_ok = false;
                    push_err(&mut diags, "GLB_BAD_ACCESSOR", format!("{mname}: {e}"));
                }
            }
        }

        if !is_collider {
            if render_prims_ok && !render_prims_geom.is_empty() {
                let geom_refs: Vec<(&[[f32; 3]], &[u32])> = render_prims_geom
                    .iter()
                    .map(|(p, i)| (p.as_slice(), i.as_slice()))
                    .collect();
                check_render_mesh_topology_m(mname, &geom_refs, &mut diags);
            }
            if matches!(
                opts.profile,
                Some(ExportProfile::Classic | ExportProfile::Mobile)
            ) && saw_uv1 != Some(true)
            {
                push_err(
                    &mut diags,
                    "UV1_MISSING",
                    format!("{mname}: Classic/Mobile profile requires TEXCOORD_1 lightmap UVs"),
                );
            }
            if !mesh_uv1_inds.is_empty() {
                check_uv1_layout(mname, &mesh_uv1_pts, &mesh_uv1_inds, opts, &mut diags);
            }
        }
    }

    if render_mesh_count == 0 && meshes_cnt > 0 {
        push_err(
            &mut diags,
            "GLB_NO_RENDER_MESH",
            "GLB contains colliders only and no render mesh",
        );
    }
    if render_min[0].is_finite() {
        let size_cm = [
            (render_max[0] - render_min[0]) * 100.0,
            (render_max[1] - render_min[1]) * 100.0,
            (render_max[2] - render_min[2]) * 100.0,
        ];
        // glTF Y-up horizontal ground plane is (X, Z)
        check_extent_and_grid_cm(
            render_mesh_name.as_deref().unwrap_or("render"),
            size_cm,
            [render_min[0] * 100.0, render_min[2] * 100.0],
            [size_cm[0], size_cm[2]],
            opts,
            &mut diags,
        );
    }
    check_studio_budgets(
        mats.len().max(used_materials.len()),
        colliders,
        render_tris,
        opts,
        &mut diags,
    );

    let ok = !diags.iter().any(|d| d.level == DiagLevel::Error);
    VerifyReport {
        ok,
        format: "glb".into(),
        meshes: meshes_cnt,
        render_tris,
        colliders,
        diagnostics: diags,
    }
}

// ============================================================================
// Independent OpenUSD ASCII (`.usda`) Parser & Verifier
// ============================================================================

#[derive(Debug, Clone, PartialEq)]
enum UsdTok {
    Word(String),
    Str(String),
    Path(String),
    LBrace,
    RBrace,
    LParen,
    RParen,
    LBracket,
    RBracket,
    Eq,
    Comma,
}

fn tokenize_usda(src: &str) -> Result<Vec<UsdTok>, String> {
    let bytes = src.as_bytes();
    let n = bytes.len();
    let mut i = 0usize;
    let mut toks = Vec::new();

    while i < n {
        let b = bytes[i];
        if b.is_ascii_whitespace() {
            i += 1;
            continue;
        }
        if b == b'#' {
            while i < n && bytes[i] != b'\n' {
                i += 1;
            }
            continue;
        }
        match b {
            b'{' => {
                toks.push(UsdTok::LBrace);
                i += 1;
            }
            b'}' => {
                toks.push(UsdTok::RBrace);
                i += 1;
            }
            b'(' => {
                toks.push(UsdTok::LParen);
                i += 1;
            }
            b')' => {
                toks.push(UsdTok::RParen);
                i += 1;
            }
            b'[' => {
                toks.push(UsdTok::LBracket);
                i += 1;
            }
            b']' => {
                toks.push(UsdTok::RBracket);
                i += 1;
            }
            b'=' => {
                toks.push(UsdTok::Eq);
                i += 1;
            }
            b',' => {
                toks.push(UsdTok::Comma);
                i += 1;
            }
            b'"' => {
                i += 1;
                let mut s = String::new();
                let mut closed = false;
                while i < n {
                    let c = bytes[i];
                    if c == b'\\' && i + 1 < n {
                        i += 1;
                        s.push(bytes[i] as char);
                        i += 1;
                    } else if c == b'"' {
                        i += 1;
                        closed = true;
                        break;
                    } else {
                        let ch = src
                            .get(i..)
                            .and_then(|tail| tail.chars().next())
                            .ok_or("invalid UTF-8 boundary in string literal")?;
                        s.push(ch);
                        i += ch.len_utf8();
                    }
                }
                if !closed {
                    return Err("unterminated string literal".into());
                }
                toks.push(UsdTok::Str(s));
            }
            b'<' => {
                i += 1;
                let start = i;
                while i < n && bytes[i] != b'>' {
                    i += 1;
                }
                if i >= n {
                    return Err("unterminated prim path <...>".into());
                }
                toks.push(UsdTok::Path(src[start..i].trim().to_string()));
                i += 1;
            }
            _ => {
                let start = i;
                while i < n {
                    let c = bytes[i];
                    if c.is_ascii_whitespace()
                        || matches!(
                            c,
                            b'{' | b'}'
                                | b'('
                                | b')'
                                | b'['
                                | b']'
                                | b'='
                                | b','
                                | b'"'
                                | b'<'
                                | b'#'
                        )
                    {
                        break;
                    }
                    i += 1;
                }
                toks.push(UsdTok::Word(src[start..i].to_string()));
            }
        }
    }
    Ok(toks)
}

#[derive(Debug, Default)]
struct UsdAttr {
    value_str: Option<String>,
    value_f64: Option<f64>,
    value_bool: Option<bool>,
    value_path: Option<String>,
    vec2s: Vec<[f32; 2]>,
    vec3s: Vec<[f32; 3]>,
    ints: Vec<u32>,
    floats: Vec<f32>,
    interpolation: Option<String>,
}

#[derive(Debug, Default)]
struct UsdPrim {
    prim_type: String,
    name: String,
    path: String,
    lod_variant: Option<String>,
    api_schemas: Vec<String>,
    attrs: BTreeMap<String, UsdAttr>,
    rels: BTreeMap<String, String>,
    children: Vec<UsdPrim>,
}

struct UsdCursor<'a> {
    toks: &'a [UsdTok],
    pos: usize,
}

impl<'a> UsdCursor<'a> {
    fn peek(&self) -> Option<&'a UsdTok> {
        self.toks.get(self.pos)
    }
    fn next(&mut self) -> Option<&'a UsdTok> {
        let t = self.toks.get(self.pos);
        if t.is_some() {
            self.pos += 1;
        }
        t
    }
    fn expect_word(&mut self) -> Result<String, String> {
        match self.next() {
            Some(UsdTok::Word(w)) => Ok(w.clone()),
            other => Err(format!("expected word, got {other:?}")),
        }
    }
    fn expect_str(&mut self) -> Result<String, String> {
        match self.next() {
            Some(UsdTok::Str(s)) => Ok(s.clone()),
            other => Err(format!("expected string, got {other:?}")),
        }
    }
}

fn skip_balanced(cur: &mut UsdCursor<'_>, open: UsdTok, close: UsdTok) -> Result<(), String> {
    let mut depth = 0usize;
    while let Some(t) = cur.next() {
        if *t == open {
            depth += 1;
        } else if *t == close {
            depth -= 1;
            if depth == 0 {
                return Ok(());
            }
        }
    }
    Err("unbalanced delimiter in USDA".into())
}

fn parse_string_list(cur: &mut UsdCursor<'_>) -> Result<Vec<String>, String> {
    match cur.next() {
        Some(UsdTok::LBracket) => {}
        other => return Err(format!("expected '[', got {other:?}")),
    }
    let mut out = Vec::new();
    while let Some(t) = cur.peek() {
        match t {
            UsdTok::RBracket => {
                cur.next();
                return Ok(out);
            }
            UsdTok::Comma => {
                cur.next();
            }
            UsdTok::Str(s) => {
                out.push(s.clone());
                cur.next();
            }
            other => return Err(format!("expected string in list, got {other:?}")),
        }
    }
    Err("unterminated '[' list".into())
}

#[derive(Default)]
struct UsdMeta {
    default_prim: Option<String>,
    up_axis: Option<String>,
    meters_per_unit: Option<f64>,
    api_schemas: Vec<String>,
    lod_default: Option<String>,
    variant_sets: Vec<String>,
    interpolation: Option<String>,
}

fn parse_metadata(cur: &mut UsdCursor<'_>) -> Result<UsdMeta, String> {
    match cur.next() {
        Some(UsdTok::LParen) => {}
        other => return Err(format!("expected '(', got {other:?}")),
    }
    let mut meta = UsdMeta::default();
    while let Some(t) = cur.peek() {
        if *t == UsdTok::RParen {
            cur.next();
            return Ok(meta);
        }
        // Skip optional qualifiers like `prepend`, `append`, `custom`
        let mut key = cur.expect_word()?;
        if matches!(
            key.as_str(),
            "prepend" | "append" | "add" | "delete" | "reorder"
        ) {
            key = cur.expect_word()?;
        }
        if !matches!(cur.peek(), Some(UsdTok::Eq)) {
            continue;
        }
        cur.next(); // '='
        match key.as_str() {
            "defaultPrim" => meta.default_prim = Some(cur.expect_str()?),
            "upAxis" => meta.up_axis = Some(cur.expect_str()?),
            "interpolation" => meta.interpolation = Some(cur.expect_str()?),
            "metersPerUnit" => {
                let w = cur.expect_word()?;
                meta.meters_per_unit = w.parse::<f64>().ok();
            }
            "apiSchemas" => meta.api_schemas.extend(parse_string_list(cur)?),
            "variantSets" => {
                if matches!(cur.peek(), Some(UsdTok::LBracket)) {
                    meta.variant_sets = parse_string_list(cur)?;
                } else {
                    meta.variant_sets.push(cur.expect_str()?);
                }
            }
            "variants" => {
                if matches!(cur.peek(), Some(UsdTok::LBrace)) {
                    cur.next();
                    while let Some(vt) = cur.peek() {
                        if *vt == UsdTok::RBrace {
                            cur.next();
                            break;
                        }
                        let _ty = cur.expect_word()?;
                        let vname = cur.expect_word()?;
                        if matches!(cur.peek(), Some(UsdTok::Eq)) {
                            cur.next();
                            let vval = cur.expect_str()?;
                            if vname == "LOD" {
                                meta.lod_default = Some(vval);
                            }
                        }
                    }
                }
            }
            _ => {
                // Skip arbitrary metadata value
                match cur.peek() {
                    Some(UsdTok::LBracket) => {
                        skip_balanced(cur, UsdTok::LBracket, UsdTok::RBracket)?
                    }
                    Some(UsdTok::LBrace) => skip_balanced(cur, UsdTok::LBrace, UsdTok::RBrace)?,
                    Some(UsdTok::LParen) => skip_balanced(cur, UsdTok::LParen, UsdTok::RParen)?,
                    Some(_) => {
                        cur.next();
                    }
                    None => return Err("unexpected EOF in metadata".into()),
                }
            }
        }
    }
    Err("unterminated '(' metadata".into())
}

fn parse_f32_tok(cur: &mut UsdCursor<'_>) -> Result<f32, String> {
    let w = cur.expect_word()?;
    w.parse::<f32>().map_err(|_| format!("invalid float '{w}'"))
}

fn parse_vec_tuple(cur: &mut UsdCursor<'_>) -> Result<Vec<f32>, String> {
    match cur.next() {
        Some(UsdTok::LParen) => {}
        other => return Err(format!("expected '(' tuple, got {other:?}")),
    }
    let mut vals = Vec::new();
    while let Some(t) = cur.peek() {
        match t {
            UsdTok::RParen => {
                cur.next();
                return Ok(vals);
            }
            UsdTok::Comma => {
                cur.next();
            }
            _ => vals.push(parse_f32_tok(cur)?),
        }
    }
    Err("unterminated tuple".into())
}

fn parse_attr_value(cur: &mut UsdCursor<'_>, attr_type: &str) -> Result<UsdAttr, String> {
    let mut attr = UsdAttr::default();
    match cur.peek() {
        Some(UsdTok::Str(s)) => {
            attr.value_str = Some(s.clone());
            cur.next();
        }
        Some(UsdTok::Path(p)) => {
            attr.value_path = Some(p.clone());
            cur.next();
        }
        Some(UsdTok::LParen) => {
            let vals = parse_vec_tuple(cur)?;
            match vals.len() {
                2 => attr.vec2s.push([vals[0], vals[1]]),
                3 => attr.vec3s.push([vals[0], vals[1], vals[2]]),
                _ => attr.floats = vals,
            }
        }
        Some(UsdTok::LBracket) => {
            cur.next();
            let is_vec3_arr = attr_type.starts_with("point3")
                || attr_type.starts_with("normal3")
                || attr_type.starts_with("float3")
                || attr_type.starts_with("color3");
            let is_vec2_arr = attr_type.starts_with("texCoord2") || attr_type.starts_with("float2");
            let is_int_arr = attr_type.starts_with("int");
            let is_float_arr = attr_type.starts_with("float") && !is_vec3_arr && !is_vec2_arr;

            while let Some(t) = cur.peek() {
                match t {
                    UsdTok::RBracket => {
                        cur.next();
                        break;
                    }
                    UsdTok::Comma => {
                        cur.next();
                    }
                    UsdTok::LParen => {
                        let vals = parse_vec_tuple(cur)?;
                        if is_vec2_arr && vals.len() == 2 {
                            attr.vec2s.push([vals[0], vals[1]]);
                        } else if vals.len() == 3 {
                            attr.vec3s.push([vals[0], vals[1], vals[2]]);
                        } else if vals.len() == 2 {
                            attr.vec2s.push([vals[0], vals[1]]);
                        }
                    }
                    UsdTok::Str(_) => {
                        cur.next();
                    }
                    UsdTok::Word(w) => {
                        if is_int_arr {
                            let v = w
                                .parse::<u32>()
                                .map_err(|_| format!("invalid uint '{w}'"))?;
                            attr.ints.push(v);
                        } else if is_float_arr {
                            let v = w
                                .parse::<f32>()
                                .map_err(|_| format!("invalid float '{w}'"))?;
                            attr.floats.push(v);
                        }
                        cur.next();
                    }
                    other => return Err(format!("unexpected token in array: {other:?}")),
                }
            }
        }
        Some(UsdTok::Word(w)) => {
            if w == "true" {
                attr.value_bool = Some(true);
            } else if w == "false" {
                attr.value_bool = Some(false);
            } else if let Ok(f) = w.parse::<f64>() {
                attr.value_f64 = Some(f);
                if w == "1" {
                    attr.value_bool = Some(true);
                } else if w == "0" {
                    attr.value_bool = Some(false);
                }
            } else {
                attr.value_str = Some(w.clone());
            }
            cur.next();
        }
        other => return Err(format!("unexpected attribute value {other:?}")),
    }

    if matches!(cur.peek(), Some(UsdTok::LParen)) {
        let m = parse_metadata(cur)?;
        attr.interpolation = m.interpolation;
    }
    Ok(attr)
}

fn parse_prim_body(
    cur: &mut UsdCursor<'_>,
    parent_path: &str,
    lod_variant: Option<&str>,
    prim: &mut UsdPrim,
) -> Result<(), String> {
    match cur.next() {
        Some(UsdTok::LBrace) => {}
        other => return Err(format!("expected '{{' for prim body, got {other:?}")),
    }
    while let Some(t) = cur.peek() {
        if *t == UsdTok::RBrace {
            cur.next();
            return Ok(());
        }
        let kw = cur.expect_word()?;
        if kw == "def" || kw == "over" || kw == "class" {
            let mut ptype = String::new();
            let pname = match cur.peek() {
                Some(UsdTok::Str(s)) => {
                    let n = s.clone();
                    cur.next();
                    n
                }
                Some(UsdTok::Word(_)) => {
                    ptype = cur.expect_word()?;
                    cur.expect_str()?
                }
                other => return Err(format!("expected prim type/name, got {other:?}")),
            };
            let meta = if matches!(cur.peek(), Some(UsdTok::LParen)) {
                parse_metadata(cur)?
            } else {
                UsdMeta::default()
            };
            let full_path = if parent_path == "/" {
                format!("/{pname}")
            } else {
                format!("{parent_path}/{pname}")
            };
            let mut child = UsdPrim {
                prim_type: ptype,
                name: pname,
                path: full_path.clone(),
                lod_variant: lod_variant.map(str::to_string),
                api_schemas: meta.api_schemas,
                ..Default::default()
            };
            parse_prim_body(cur, &full_path, lod_variant, &mut child)?;
            prim.children.push(child);
        } else if kw == "variantSet" {
            let set_name = cur.expect_str()?;
            match cur.next() {
                Some(UsdTok::Eq) => {}
                other => return Err(format!("expected '=' after variantSet, got {other:?}")),
            }
            match cur.next() {
                Some(UsdTok::LBrace) => {}
                other => return Err(format!("expected '{{' for variantSet, got {other:?}")),
            }
            while let Some(vt) = cur.peek() {
                if *vt == UsdTok::RBrace {
                    cur.next();
                    break;
                }
                let vname = cur.expect_str()?;
                let next_lod = if set_name == "LOD" {
                    Some(vname.as_str())
                } else {
                    lod_variant
                };
                parse_prim_body(cur, parent_path, next_lod, prim)?;
            }
        } else if kw == "rel" {
            let rname = cur.expect_word()?;
            if matches!(cur.peek(), Some(UsdTok::Eq)) {
                cur.next();
                match cur.next() {
                    Some(UsdTok::Path(p)) => {
                        prim.rels.insert(rname, p.clone());
                    }
                    Some(UsdTok::LBracket) => {
                        skip_balanced(cur, UsdTok::LBracket, UsdTok::RBracket)?;
                    }
                    _ => {}
                }
            }
        } else {
            // Property / attribute: [custom] [uniform] <type> <name> [= <value>]
            let mut ty = kw;
            if ty == "custom" {
                ty = cur.expect_word()?;
            }
            if ty == "uniform" {
                ty = cur.expect_word()?;
            }
            if matches!(cur.peek(), Some(UsdTok::LBracket)) {
                cur.next();
                if matches!(cur.peek(), Some(UsdTok::RBracket)) {
                    cur.next();
                    ty.push_str("[]");
                } else {
                    return Err("expected ']' after '[' in attribute type".into());
                }
            }
            let aname = cur.expect_word()?;
            if matches!(cur.peek(), Some(UsdTok::Eq)) {
                cur.next();
                let attr = parse_attr_value(cur, &ty)?;
                prim.attrs.insert(aname, attr);
            } else if matches!(cur.peek(), Some(UsdTok::LParen)) {
                let _ = parse_metadata(cur)?;
            }
        }
    }
    Err("unterminated '{' prim body".into())
}

struct UsdStage {
    meta: UsdMeta,
    root_prims: Vec<UsdPrim>,
}

fn parse_usda_stage(usda: &str) -> Result<UsdStage, String> {
    let trimmed = usda.trim_start_matches('\u{feff}').trim_start();
    if !trimmed.starts_with("#usda 1.0") {
        return Err("missing #usda 1.0 header".into());
    }
    let toks = tokenize_usda(trimmed)?;
    let mut cur = UsdCursor {
        toks: &toks,
        pos: 0,
    };
    let meta = if matches!(cur.peek(), Some(UsdTok::LParen)) {
        parse_metadata(&mut cur)?
    } else {
        UsdMeta::default()
    };
    let mut dummy_root = UsdPrim::default();
    // Parse top-level prims
    while cur.peek().is_some() {
        let kw = cur.expect_word()?;
        if kw != "def" && kw != "over" && kw != "class" {
            return Err(format!("unexpected top-level token '{kw}'"));
        }
        let mut ptype = String::new();
        let pname = match cur.peek() {
            Some(UsdTok::Str(s)) => {
                let n = s.clone();
                cur.next();
                n
            }
            Some(UsdTok::Word(_)) => {
                ptype = cur.expect_word()?;
                cur.expect_str()?
            }
            other => return Err(format!("expected top-level prim name, got {other:?}")),
        };
        let pmeta = if matches!(cur.peek(), Some(UsdTok::LParen)) {
            parse_metadata(&mut cur)?
        } else {
            UsdMeta::default()
        };
        let path = format!("/{pname}");
        let mut p = UsdPrim {
            prim_type: ptype,
            name: pname,
            path: path.clone(),
            lod_variant: None,
            api_schemas: pmeta.api_schemas,
            ..Default::default()
        };
        if let Some(d) = pmeta.lod_default {
            p.attrs.insert(
                "__lod_default".into(),
                UsdAttr {
                    value_str: Some(d),
                    ..Default::default()
                },
            );
        }
        parse_prim_body(&mut cur, &path, None, &mut p)?;
        dummy_root.children.push(p);
    }
    Ok(UsdStage {
        meta,
        root_prims: dummy_root.children,
    })
}

fn collect_prims<'a>(prim: &'a UsdPrim, out: &mut Vec<&'a UsdPrim>) {
    out.push(prim);
    for c in &prim.children {
        collect_prims(c, out);
    }
}

fn check_usda_xform_scale(prim: &UsdPrim, diags: &mut Vec<Diagnostic>) {
    if let Some(scale) = prim.attrs.get("xformOp:scale") {
        if let Some(s) = scale.vec3s.first() {
            if !s.iter().all(|v| v.is_finite())
                || (s[0] - 1.0).abs() > 1e-4
                || (s[1] - 1.0).abs() > 1e-4
                || (s[2] - 1.0).abs() > 1e-4
            {
                push_err(
                    diags,
                    "USD_NON_IDENTITY_SCALE",
                    format!("{}: non-identity xformOp:scale {:?}", prim.name, s),
                );
            }
        }
    }
    if let Some(t) = prim.attrs.get("xformOp:translate") {
        if let Some(v) = t.vec3s.first() {
            if v.iter().any(|x| !x.is_finite()) {
                push_err(
                    diags,
                    "USD_BAD_TRANSFORM",
                    format!("{}: non-finite translate", prim.name),
                );
            }
        }
    }
    if let Some(o) = prim.attrs.get("xformOp:orient") {
        let q = &o.floats;
        if q.len() != 4 || q.iter().any(|x| !x.is_finite()) {
            push_err(
                diags,
                "USD_BAD_TRANSFORM",
                format!("{}: invalid xformOp:orient", prim.name),
            );
        } else {
            let len = ((q[0] as f64).powi(2)
                + (q[1] as f64).powi(2)
                + (q[2] as f64).powi(2)
                + (q[3] as f64).powi(2))
            .sqrt();
            if (len - 1.0).abs() > 1e-3 {
                push_err(
                    diags,
                    "USD_BAD_TRANSFORM",
                    format!("{}: non-unit xformOp:orient (len={len:.5})", prim.name),
                );
            }
        }
    }
}

pub fn verify_usda_str(usda: &str) -> VerifyReport {
    verify_usda_with_options(usda, &VerifyOptions::default())
}

pub fn verify_usda_with_options(usda: &str, opts: &VerifyOptions) -> VerifyReport {
    let mut diags = Vec::new();
    let stage = match parse_usda_stage(usda) {
        Ok(s) => s,
        Err(e) => {
            let code = if e.contains("#usda 1.0") {
                "USD_BAD_HEADER"
            } else if e.contains("unbalanced") || e.contains("unterminated") {
                "USD_UNBALANCED_BRACES"
            } else {
                "USD_SYNTAX_ERROR"
            };
            push_err(&mut diags, code, e);
            return VerifyReport {
                ok: false,
                format: "usda".into(),
                meshes: 0,
                render_tris: 0,
                colliders: 0,
                diagnostics: diags,
            };
        }
    };

    if stage.meta.up_axis.as_deref() != Some("Z") {
        push_err(&mut diags, "USD_BAD_UPAXIS", "missing or non-'Z' upAxis");
    }
    if !stage
        .meta
        .meters_per_unit
        .is_some_and(|m| (m - 0.01).abs() <= 1e-5)
    {
        push_err(
            &mut diags,
            "USD_BAD_UNITS",
            "missing or non-0.01 metersPerUnit",
        );
    }
    match stage.meta.default_prim {
        Some(ref dp) if stage.root_prims.iter().any(|p| p.name == *dp) => {}
        Some(ref dp) => push_err(
            &mut diags,
            "USD_BAD_DEFAULT_PRIM",
            format!("defaultPrim '{dp}' not found at root"),
        ),
        None => push_err(
            &mut diags,
            "USD_BAD_DEFAULT_PRIM",
            "missing stage defaultPrim",
        ),
    }

    let mut all_prims = Vec::new();
    for rp in &stage.root_prims {
        collect_prims(rp, &mut all_prims);
    }

    // Validate materials and collect translucent material paths
    let mut mat_paths: BTreeSet<String> = BTreeSet::new();
    let mut mat_translucent: BTreeMap<String, bool> = BTreeMap::new();
    let mut material_count = 0usize;
    for p in &all_prims {
        if p.prim_type == "Xform" {
            check_usda_xform_scale(p, &mut diags);
        }
        if p.prim_type == "Material" {
            material_count += 1;
            mat_paths.insert(p.path.clone());
            let mut found_surface = false;
            let mut translucent = false;
            if let Some(attr) = p.attrs.get("forma:transmission") {
                match attr.value_f64 {
                    Some(transmission) if transmission > 0.0 && transmission <= 1.0 => {
                        translucent = true;
                        diags.push(Diagnostic {
                            level: DiagLevel::Info,
                            code: "USD_TRANSMISSION_APPROXIMATED".into(),
                            message: format!(
                                "{}: UsdPreviewSurface approximates transmission with opacity",
                                p.name
                            ),
                        });
                    }
                    Some(0.0) => {}
                    _ => push_err(
                        &mut diags,
                        "USD_BAD_MATERIAL",
                        format!("{}: forma:transmission out of [0,1]", p.name),
                    ),
                }
            }
            for ch in &p.children {
                if ch.prim_type == "Shader"
                    && ch.attrs.get("info:id").and_then(|a| a.value_str.as_deref())
                        == Some("UsdPreviewSurface")
                {
                    found_surface = true;
                    if let Some(dc) = ch.attrs.get("inputs:diffuseColor") {
                        if let Some(c) = dc.vec3s.first() {
                            if c.iter()
                                .any(|v| !v.is_finite() || *v < -1e-4 || *v > 1.0001)
                            {
                                push_err(
                                    &mut diags,
                                    "USD_BAD_MATERIAL",
                                    format!("{}: inputs:diffuseColor out of [0,1]", p.name),
                                );
                            }
                        }
                    }
                    for sname in ["inputs:metallic", "inputs:roughness", "inputs:opacity"] {
                        if let Some(a) = ch.attrs.get(sname) {
                            match a.value_f64 {
                                Some(v) if v.is_finite() && (-1e-4..=1.0001).contains(&v) => {
                                    if sname == "inputs:opacity" && v < 1.0 {
                                        translucent = true;
                                    }
                                }
                                _ => push_err(
                                    &mut diags,
                                    "USD_BAD_MATERIAL",
                                    format!("{}: {sname} out of [0,1]", p.name),
                                ),
                            }
                        }
                    }
                }
            }
            if !found_surface {
                push_err(
                    &mut diags,
                    "USD_BAD_MATERIAL",
                    format!("{}: Material missing UsdPreviewSurface shader", p.name),
                );
            }
            mat_translucent.insert(p.path.clone(), translucent);
        }
    }

    let mut meshes = 0usize;
    let mut colliders = 0usize;
    let mut lod0_tris: Option<usize> = None;
    let mut single_tris = 0usize;
    let mut render_mesh_count = 0usize;
    let mut render_min_cm = [f32::INFINITY; 3];
    let mut render_max_cm = [f32::NEG_INFINITY; 3];
    let mut used_materials: BTreeSet<String> = BTreeSet::new();

    for p in &all_prims {
        if p.prim_type != "Mesh" {
            continue;
        }
        let disp_name = match p.lod_variant.as_deref() {
            Some(v) => format!("{v}/{}", p.name),
            None => p.name.clone(),
        };
        meshes += 1;
        check_usda_xform_scale(p, &mut diags);

        let has_coll_api = p.api_schemas.iter().any(|s| s == "PhysicsCollisionAPI");
        let has_mesh_coll_api = p.api_schemas.iter().any(|s| s == "PhysicsMeshCollisionAPI");
        let has_mat_api = p.api_schemas.iter().any(|s| s == "MaterialBindingAPI");
        let has_purpose_guide =
            p.attrs.get("purpose").and_then(|a| a.value_str.as_deref()) == Some("guide");
        let has_st = p.attrs.contains_key("primvars:st");
        let has_subsets = p.children.iter().any(|c| c.prim_type == "GeomSubset");
        let has_render_hints = has_mat_api || has_st || has_subsets || p.lod_variant.is_some();

        // Name-independent collider classification via USD Physics APIs & purpose="guide".
        // Also catches bare UCX_/UBX_/UCP_/USP_ meshes that mistakenly omitted Physics APIs.
        let is_legacy_named = p.name.starts_with("UCX_")
            || p.name.starts_with("UBX_")
            || p.name.starts_with("UCP_")
            || p.name.starts_with("USP_");
        let is_collider = has_purpose_guide
            || (has_mesh_coll_api && !has_render_hints)
            || (is_legacy_named && !has_render_hints);

        if p.attrs
            .get("subdivisionScheme")
            .and_then(|a| a.value_str.as_deref())
            != Some("none")
        {
            push_err(
                &mut diags,
                "USD_SUBDIV_MISSING",
                format!("{}: missing subdivisionScheme = \"none\"", p.name),
            );
        }
        if p.attrs
            .get("orientation")
            .and_then(|a| a.value_str.as_deref())
            != Some("rightHanded")
        {
            push_err(
                &mut diags,
                "USD_ORIENT_MISSING",
                format!("{}: missing orientation = \"rightHanded\"", p.name),
            );
        }

        let pts = p
            .attrs
            .get("points")
            .map(|a| a.vec3s.as_slice())
            .unwrap_or(&[]);
        let counts = p
            .attrs
            .get("faceVertexCounts")
            .map(|a| a.ints.as_slice())
            .unwrap_or(&[]);
        let inds = p
            .attrs
            .get("faceVertexIndices")
            .map(|a| a.ints.as_slice())
            .unwrap_or(&[]);

        let bad_counts = counts.is_empty() || counts.iter().any(|&c| c != 3);
        let pts_finite = !pts.is_empty()
            && pts
                .iter()
                .all(|v| v[0].is_finite() && v[1].is_finite() && v[2].is_finite());
        let inds_in_bounds = !inds.is_empty()
            && counts.len().checked_mul(3) == Some(inds.len())
            && inds.iter().all(|&ix| (ix as usize) < pts.len());
        if bad_counts || !pts_finite || !inds_in_bounds {
            push_err(
                &mut diags,
                "USD_BAD_TOPOLOGY",
                format!("{}: invalid points/counts/indices", p.name),
            );
            continue;
        }

        // Verify extent matches points AABB in cm
        match p.attrs.get("extent").map(|a| a.vec3s.as_slice()) {
            Some([emin, emax]) => {
                let (mn, mx) = aabb_f32(pts);
                for k in 0..3 {
                    if !emin[k].is_finite()
                        || !emax[k].is_finite()
                        || (emin[k] - mn[k]).abs() > 1e-2
                        || (emax[k] - mx[k]).abs() > 1e-2
                    {
                        push_err(
                            &mut diags,
                            "USD_EXTENT_MISMATCH",
                            format!("{}: extent does not match points AABB", p.name),
                        );
                        break;
                    }
                }
            }
            _ => push_err(
                &mut diags,
                "USD_EXTENT_MISSING",
                format!("{}: missing extent bounds", p.name),
            ),
        }

        if is_collider {
            colliders += 1;
            if p.lod_variant.is_some() {
                push_err(
                    &mut diags,
                    "USD_COLLIDER_IN_LOD",
                    format!("{}: collider must live outside variantSet \"LOD\"", p.name),
                );
            }
            if !has_coll_api || !has_mesh_coll_api {
                push_err(
                    &mut diags,
                    "USD_COLLIDER_API",
                    format!(
                        "{}: collider requires PhysicsCollisionAPI and PhysicsMeshCollisionAPI",
                        p.name
                    ),
                );
            }
            if !has_purpose_guide {
                push_err(
                    &mut diags,
                    "USD_COLLIDER_PURPOSE",
                    format!("{}: missing purpose = \"guide\"", p.name),
                );
            }
            if p.attrs
                .get("physics:collisionEnabled")
                .and_then(|a| a.value_bool)
                != Some(true)
            {
                push_err(
                    &mut diags,
                    "USD_COLLISION_DISABLED",
                    format!(
                        "{}: PhysicsCollisionAPI requires physics:collisionEnabled = true|1",
                        p.name
                    ),
                );
            }
            let approx = p
                .attrs
                .get("physics:approximation")
                .and_then(|a| a.value_str.as_deref());
            if !matches!(approx, Some("none" | "convexHull" | "boundingCube")) {
                push_err(
                    &mut diags,
                    "USD_COLLIDER_APPROX",
                    format!("{}: collider physics:approximation must be \"none\", \"convexHull\", or \"boundingCube\"", p.name),
                );
            }
            verify_hull_geometry(&p.name, pts, inds, 0.01, opts, &mut diags);
            continue;
        }

        // Render mesh (optionally with PhysicsCollisionAPI for Unreal guide collision or inline PhysicsMeshCollisionAPI)
        render_mesh_count += 1;
        if has_coll_api
            && p.attrs
                .get("physics:collisionEnabled")
                .and_then(|a| a.value_bool)
                != Some(true)
        {
            push_err(
                &mut diags,
                "USD_COLLISION_DISABLED",
                format!(
                    "{}: PhysicsCollisionAPI requires physics:collisionEnabled = true|1",
                    p.name
                ),
            );
        }
        if has_mesh_coll_api {
            colliders += 1;
            if p.attrs
                .get("physics:collisionEnabled")
                .and_then(|a| a.value_bool)
                != Some(true)
            {
                push_err(
                    &mut diags,
                    "USD_COLLISION_DISABLED",
                    format!(
                        "{}: PhysicsCollisionAPI requires physics:collisionEnabled = true|1",
                        p.name
                    ),
                );
            }
            let approx = p
                .attrs
                .get("physics:approximation")
                .and_then(|a| a.value_str.as_deref());
            if !matches!(approx, Some("convexHull" | "boundingCube" | "none")) {
                push_err(
                    &mut diags,
                    "USD_COLLIDER_APPROX",
                    format!("{}: invalid physics:approximation", p.name),
                );
            }
        }

        let is_primary_lod = match p.lod_variant.as_deref() {
            Some("LOD0") => {
                lod0_tris = Some(lod0_tris.unwrap_or(0) + counts.len());
                true
            }
            Some(_) => false,
            None => {
                single_tris += counts.len();
                true
            }
        };
        if is_primary_lod {
            for pt in pts {
                for k in 0..3 {
                    render_min_cm[k] = render_min_cm[k].min(pt[k]);
                    render_max_cm[k] = render_max_cm[k].max(pt[k]);
                }
            }
        }

        let pts_m: Vec<[f32; 3]> = pts
            .iter()
            .map(|v| [v[0] * 0.01, v[1] * 0.01, v[2] * 0.01])
            .collect();
        check_render_mesh_topology_m(&disp_name, &[(&pts_m, inds)], &mut diags);

        // Expand normals to face-varying corners
        let nrms_fv: Option<Vec<[f32; 3]>> = match p.attrs.get("normals") {
            Some(na) => {
                let interp = na.interpolation.as_deref().unwrap_or("vertex");
                if interp == "faceVarying" && na.vec3s.len() == inds.len() {
                    Some(na.vec3s.clone())
                } else if interp == "vertex" && na.vec3s.len() == pts.len() {
                    Some(inds.iter().map(|&ix| na.vec3s[ix as usize]).collect())
                } else {
                    push_err(
                        &mut diags,
                        "USD_ATTR_LEN_MISMATCH",
                        format!("{}: normals count mismatch", p.name),
                    );
                    None
                }
            }
            None => {
                push_err(
                    &mut diags,
                    "USD_NORMAL_MISSING",
                    format!("{}: missing normals", p.name),
                );
                None
            }
        };

        // Expand primvars:st to face-varying corners
        let uv0_fv: Option<Vec<[f32; 2]>> = match p.attrs.get("primvars:st") {
            Some(st) => {
                let interp = st.interpolation.as_deref().unwrap_or("vertex");
                if let Some(st_inds) = p.attrs.get("primvars:st:indices") {
                    let expected = if interp == "faceVarying" {
                        inds.len()
                    } else {
                        pts.len()
                    };
                    if st_inds.ints.len() != expected
                        || st_inds
                            .ints
                            .iter()
                            .any(|&ix| (ix as usize) >= st.vec2s.len())
                    {
                        push_err(
                            &mut diags,
                            "USD_BAD_PRIMVAR",
                            format!("{}: invalid primvars:st:indices", p.name),
                        );
                        None
                    } else if interp == "faceVarying" {
                        Some(
                            st_inds
                                .ints
                                .iter()
                                .map(|&ix| st.vec2s[ix as usize])
                                .collect(),
                        )
                    } else {
                        Some(
                            inds.iter()
                                .map(|&ix| st.vec2s[st_inds.ints[ix as usize] as usize])
                                .collect(),
                        )
                    }
                } else if interp == "faceVarying" && st.vec2s.len() == inds.len() {
                    Some(st.vec2s.clone())
                } else if interp == "vertex" && st.vec2s.len() == pts.len() {
                    Some(inds.iter().map(|&ix| st.vec2s[ix as usize]).collect())
                } else {
                    push_err(
                        &mut diags,
                        "USD_ATTR_LEN_MISMATCH",
                        format!("{}: primvars:st count mismatch", p.name),
                    );
                    None
                }
            }
            None => {
                push_err(
                    &mut diags,
                    "USD_UV0_MISSING",
                    format!("{}: missing primvars:st", p.name),
                );
                None
            }
        };

        if let (Some(nrms), Some(uv0s)) = (&nrms_fv, &uv0_fv) {
            let fv_inds: Vec<u32> = (0..inds.len() as u32).collect();
            let fv_pos: Vec<[f32; 3]> = inds.iter().map(|&ix| pts_m[ix as usize]).collect();
            check_render_prim_geometry_m(
                &disp_name, &fv_pos, &fv_inds, nrms, uv0s, opts, &mut diags,
            );
        } else {
            check_render_degenerate_tris_m(&disp_name, &pts_m, inds, &mut diags);
        }

        // primvars:st1 (Lightmap UV1)
        if let Some(st1) = p.attrs.get("primvars:st1") {
            let interp = st1.interpolation.as_deref().unwrap_or("vertex");
            let uv1_fv: Option<Vec<[f32; 2]>> =
                if let Some(st1_inds) = p.attrs.get("primvars:st1:indices") {
                    let expected = if interp == "faceVarying" {
                        inds.len()
                    } else {
                        pts.len()
                    };
                    if st1_inds.ints.len() != expected
                        || st1_inds
                            .ints
                            .iter()
                            .any(|&ix| (ix as usize) >= st1.vec2s.len())
                    {
                        push_err(
                            &mut diags,
                            "USD_BAD_PRIMVAR",
                            format!("{disp_name}: invalid primvars:st1:indices"),
                        );
                        None
                    } else if interp == "faceVarying" {
                        Some(
                            st1_inds
                                .ints
                                .iter()
                                .map(|&ix| st1.vec2s[ix as usize])
                                .collect(),
                        )
                    } else {
                        Some(
                            inds.iter()
                                .map(|&ix| st1.vec2s[st1_inds.ints[ix as usize] as usize])
                                .collect(),
                        )
                    }
                } else if interp == "faceVarying" && st1.vec2s.len() == inds.len() {
                    Some(st1.vec2s.clone())
                } else if interp == "vertex" && st1.vec2s.len() == pts.len() {
                    Some(inds.iter().map(|&ix| st1.vec2s[ix as usize]).collect())
                } else {
                    push_err(
                        &mut diags,
                        "USD_ATTR_LEN_MISMATCH",
                        format!("{disp_name}: primvars:st1 count mismatch"),
                    );
                    None
                };
            if let Some(u1s) = uv1_fv {
                let fv_inds: Vec<u32> = (0..inds.len() as u32).collect();
                check_uv1_layout(&disp_name, &u1s, &fv_inds, opts, &mut diags);
            }
        } else if matches!(
            opts.profile,
            Some(ExportProfile::Classic | ExportProfile::Mobile)
        ) {
            push_err(
                &mut diags,
                "UV1_MISSING",
                format!("{disp_name}: Classic/Mobile profile requires primvars:st1"),
            );
        }

        // Tier 2 (isolatable): validate primvars:displayColor / displayOpacity / mask channels
        if let Some(dc) = p.attrs.get("primvars:displayColor") {
            let expected = if dc.interpolation.as_deref() == Some("faceVarying") {
                inds.len()
            } else {
                pts.len()
            };
            if dc.vec3s.len() != expected {
                push_err(
                    &mut diags,
                    "USD_ATTR_LEN_MISMATCH",
                    format!("{}: primvars:displayColor count mismatch", p.name),
                );
            } else if dc.vec3s.iter().any(|c| {
                c.iter()
                    .any(|v| !v.is_finite() || *v < -1e-4 || *v > 1.0001)
            }) {
                push_err(
                    &mut diags,
                    "USD_BAD_COLOR",
                    format!("{}: primvars:displayColor out of [0,1]", p.name),
                );
            }
        }
        for pname in [
            "primvars:displayOpacity",
            "primvars:ao",
            "primvars:edgeWear",
            "primvars:height",
            "primvars:blend",
        ] {
            if let Some(attr) = p.attrs.get(pname) {
                let expected = if attr.interpolation.as_deref() == Some("faceVarying") {
                    inds.len()
                } else {
                    pts.len()
                };
                if attr.floats.len() != expected {
                    push_err(
                        &mut diags,
                        "USD_ATTR_LEN_MISMATCH",
                        format!("{}: {pname} count mismatch", p.name),
                    );
                } else if attr
                    .floats
                    .iter()
                    .any(|v| !v.is_finite() || *v < -1e-4 || *v > 1.0001)
                {
                    push_err(
                        &mut diags,
                        "USD_BAD_COLOR",
                        format!("{}: {pname} out of [0,1]", p.name),
                    );
                }
            }
        }

        // Validate GeomSubsets & material bindings
        let mat_subsets: Vec<&UsdPrim> = p
            .children
            .iter()
            .filter(|c| {
                c.prim_type == "GeomSubset"
                    && c.attrs
                        .get("familyName")
                        .and_then(|a| a.value_str.as_deref())
                        == Some("materialBind")
            })
            .collect();
        if !mat_subsets.is_empty() {
            let ftype = p
                .attrs
                .get("subsetFamily:materialBind:familyType")
                .and_then(|a| a.value_str.as_deref());
            if !matches!(ftype, Some("partition" | "nonOverlapping")) {
                push_err(
                    &mut diags,
                    "USD_SUBSET_FAMILY_TYPE",
                    format!("{}: GeomSubsets require subsetFamily:materialBind:familyType = \"partition\" or \"nonOverlapping\"", p.name),
                );
            }
            let mut seen_faces = BTreeSet::new();
            for sub in &mat_subsets {
                if sub
                    .attrs
                    .get("elementType")
                    .and_then(|a| a.value_str.as_deref())
                    != Some("face")
                {
                    push_err(
                        &mut diags,
                        "USD_BAD_SUBSET",
                        format!(
                            "{}: GeomSubset {} elementType must be \"face\"",
                            p.name, sub.name
                        ),
                    );
                }
                if let Some(sub_inds) = sub.attrs.get("indices") {
                    for &fi in &sub_inds.ints {
                        if (fi as usize) >= counts.len() {
                            push_err(
                                &mut diags,
                                "USD_BAD_SUBSET",
                                format!(
                                    "{}: GeomSubset {} face index {fi} out of bounds",
                                    p.name, sub.name
                                ),
                            );
                            break;
                        }
                        if !seen_faces.insert(fi) {
                            push_err(
                                &mut diags,
                                "USD_BAD_SUBSET",
                                format!("{}: GeomSubset {} overlaps face {fi}", p.name, sub.name),
                            );
                            break;
                        }
                    }
                }
                match sub.rels.get("material:binding") {
                    Some(target) if mat_paths.contains(target) => {
                        used_materials.insert(target.clone());
                        if opts.profile == Some(ExportProfile::Nanite)
                            && mat_translucent.get(target).copied() == Some(true)
                        {
                            push_err(
                                &mut diags,
                                "NANITE_TRANSLUCENT",
                                format!(
                                    "{}: Nanite profile rejects translucent material {target}",
                                    p.name
                                ),
                            );
                        }
                    }
                    Some(target) => push_err(
                        &mut diags,
                        "USD_BAD_MATERIAL_BINDING",
                        format!("{}: material:binding <{target}> not found", sub.name),
                    ),
                    None => push_err(
                        &mut diags,
                        "USD_BAD_MATERIAL_BINDING",
                        format!(
                            "{}: GeomSubset {} missing material:binding",
                            p.name, sub.name
                        ),
                    ),
                }
            }
            if ftype == Some("partition") && seen_faces.len() != counts.len() {
                push_err(
                    &mut diags,
                    "USD_BAD_SUBSET",
                    format!(
                        "{}: materialBind partition covers {} of {} faces",
                        p.name,
                        seen_faces.len(),
                        counts.len()
                    ),
                );
            }
        } else if let Some(target) = p.rels.get("material:binding") {
            if mat_paths.contains(target) {
                used_materials.insert(target.clone());
                if opts.profile == Some(ExportProfile::Nanite)
                    && mat_translucent.get(target).copied() == Some(true)
                {
                    push_err(
                        &mut diags,
                        "NANITE_TRANSLUCENT",
                        format!(
                            "{}: Nanite profile rejects translucent material {target}",
                            p.name
                        ),
                    );
                }
            } else {
                push_err(
                    &mut diags,
                    "USD_BAD_MATERIAL_BINDING",
                    format!("{}: material:binding <{target}> not found", p.name),
                );
            }
        }
    }

    if meshes == 0 {
        push_err(&mut diags, "USD_NO_MESHES", "no def Mesh prims found");
    } else if render_mesh_count == 0 {
        push_err(
            &mut diags,
            "USD_NO_RENDER_MESH",
            "USDA contains colliders only and no render mesh",
        );
    }

    let render_tris = lod0_tris.unwrap_or(single_tris);
    if render_min_cm[0].is_finite() {
        let size_cm = [
            render_max_cm[0] - render_min_cm[0],
            render_max_cm[1] - render_min_cm[1],
            render_max_cm[2] - render_min_cm[2],
        ];
        // USD Z-up horizontal ground plane is (X, Y)
        check_extent_and_grid_cm(
            stage.meta.default_prim.as_deref().unwrap_or("render"),
            size_cm,
            [render_min_cm[0], render_min_cm[1]],
            [size_cm[0], size_cm[1]],
            opts,
            &mut diags,
        );
    }
    check_studio_budgets(
        material_count.max(used_materials.len()),
        colliders,
        render_tris,
        opts,
        &mut diags,
    );

    let ok = !diags.iter().any(|d| d.level == DiagLevel::Error);
    VerifyReport {
        ok,
        format: "usda".into(),
        meshes,
        render_tris,
        colliders,
        diagnostics: diags,
    }
}

// ============================================================================
// Lightmap UV1 Layout & Sutherland-Hodgman Overlap Checker
// ============================================================================

fn orient2d(a: [f64; 2], b: [f64; 2], c: [f64; 2]) -> f64 {
    (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
}

/// Strict interior overlap check between two 2D triangles via Sutherland-Hodgman
/// polygon clipping (zero false positives on shared vertices/edges; catches coincident
/// and thin-sliver overlaps).
fn tri2d_strict_overlap(mut a: [[f64; 2]; 3], mut b: [[f64; 2]; 3]) -> bool {
    let area_a = orient2d(a[0], a[1], a[2]);
    if area_a.abs() <= 1e-12 {
        return false;
    }
    if area_a < 0.0 {
        a.swap(1, 2);
    }
    let area_b = orient2d(b[0], b[1], b[2]);
    if area_b.abs() <= 1e-12 {
        return false;
    }
    if area_b < 0.0 {
        b.swap(1, 2);
    }

    let mut poly: Vec<[f64; 2]> = a.to_vec();
    let mut next: Vec<[f64; 2]> = Vec::with_capacity(8);
    for i in 0..3 {
        let p = b[i];
        let q = b[(i + 1) % 3];
        next.clear();
        if poly.is_empty() {
            break;
        }
        let m = poly.len();
        for j in 0..m {
            let cur = poly[j];
            let nxt = poly[(j + 1) % m];
            let d_cur = orient2d(p, q, cur);
            let d_nxt = orient2d(p, q, nxt);
            let in_cur = d_cur >= 0.0;
            let in_nxt = d_nxt >= 0.0;
            if in_cur && in_nxt {
                next.push(nxt);
            } else if in_cur && !in_nxt {
                let denom = d_cur - d_nxt;
                if denom.abs() > 1e-18 {
                    let t = d_cur / denom;
                    next.push([
                        cur[0] + (nxt[0] - cur[0]) * t,
                        cur[1] + (nxt[1] - cur[1]) * t,
                    ]);
                }
            } else if !in_cur && in_nxt {
                let denom = d_cur - d_nxt;
                if denom.abs() > 1e-18 {
                    let t = d_cur / denom;
                    next.push([
                        cur[0] + (nxt[0] - cur[0]) * t,
                        cur[1] + (nxt[1] - cur[1]) * t,
                    ]);
                }
                next.push(nxt);
            }
        }
        std::mem::swap(&mut poly, &mut next);
    }
    if poly.len() < 3 {
        return false;
    }
    let mut inter_area2 = 0.0;
    for i in 0..poly.len() {
        let p = poly[i];
        let q = poly[(i + 1) % poly.len()];
        inter_area2 += p[0] * q[1] - q[0] * p[1];
    }
    (0.5 * inter_area2.abs()) > 1e-8
}

fn check_uv1_layout(
    mname: &str,
    uvs: &[[f32; 2]],
    inds: &[u32],
    opts: &VerifyOptions,
    diags: &mut Vec<Diagnostic>,
) {
    let mut oob = false;
    let mut degen = 0usize;
    let mut subtexel = 0usize;
    let mut tris: Vec<([f64; 4], [[f64; 2]; 3])> = Vec::with_capacity(inds.len() / 3);
    for tri in inds.chunks_exact(3) {
        let a = uvs[tri[0] as usize];
        let b = uvs[tri[1] as usize];
        let c = uvs[tri[2] as usize];
        let mut tri_finite = true;
        for p in [a, b, c] {
            if !p[0].is_finite() || !p[1].is_finite() {
                oob = true;
                tri_finite = false;
            } else if p[0] < -1e-4 || p[0] > 1.0001 || p[1] < -1e-4 || p[1] > 1.0001 {
                oob = true;
            }
        }
        if !tri_finite {
            continue;
        }
        let t2 = [
            [a[0] as f64, a[1] as f64],
            [b[0] as f64, b[1] as f64],
            [c[0] as f64, c[1] as f64],
        ];
        let area = 0.5 * orient2d(t2[0], t2[1], t2[2]).abs();
        if area <= 1e-11 {
            degen += 1;
            continue;
        }
        if area < 1e-7 {
            subtexel += 1;
        }
        let minx = t2[0][0].min(t2[1][0]).min(t2[2][0]);
        let maxx = t2[0][0].max(t2[1][0]).max(t2[2][0]);
        let miny = t2[0][1].min(t2[1][1]).min(t2[2][1]);
        let maxy = t2[0][1].max(t2[1][1]).max(t2[2][1]);
        tris.push(([minx, miny, maxx, maxy], t2));
    }
    if oob {
        push_err(
            diags,
            "UV1_OUT_OF_BOUNDS",
            format!("{mname}: UV1 leaves [0,1] lightmap bounds"),
        );
    }
    if degen > 0 {
        push_err(
            diags,
            "UV1_DEGENERATE",
            format!("{mname}: {degen} degenerate/zero-area UV1 triangles"),
        );
    }
    if subtexel > 0 {
        push_policy(
            diags,
            opts.strict,
            "UV1_SUBTEXEL",
            format!("{mname}: {subtexel} UV1 triangles have near-zero area"),
        );
    }
    // 16x16 uniform grid broadphase for UV1 triangle overlap
    let mut cells: Vec<Vec<usize>> = vec![Vec::new(); 256];
    for (ti, (bb, _)) in tris.iter().enumerate() {
        let x0 = ((bb[0] * 16.0).floor() as isize).clamp(0, 15) as usize;
        let x1 = ((bb[2] * 16.0).floor() as isize).clamp(0, 15) as usize;
        let y0 = ((bb[1] * 16.0).floor() as isize).clamp(0, 15) as usize;
        let y1 = ((bb[3] * 16.0).floor() as isize).clamp(0, 15) as usize;
        for gy in y0..=y1 {
            for gx in x0..=x1 {
                cells[gy * 16 + gx].push(ti);
            }
        }
    }
    let mut overlaps = 0usize;
    let mut checked = BTreeSet::new();
    for cell in &cells {
        for ii in 0..cell.len() {
            let i = cell[ii];
            for &j in cell.iter().skip(ii + 1) {
                let key = if i < j { (i, j) } else { (j, i) };
                if !checked.insert(key) {
                    continue;
                }
                let (ba, ta) = &tris[i];
                let (bb, tb) = &tris[j];
                if ba[2] < bb[0] || bb[2] < ba[0] || ba[3] < bb[1] || bb[3] < ba[1] {
                    continue;
                }
                if tri2d_strict_overlap(*ta, *tb) {
                    overlaps += 1;
                    if overlaps >= 8 {
                        break;
                    }
                }
            }
            if overlaps >= 8 {
                break;
            }
        }
        if overlaps >= 8 {
            break;
        }
    }
    if overlaps > 0 {
        push_err(
            diags,
            "UV1_OVERLAP",
            format!("{mname}: detected {overlaps}+ overlapping UV1 triangles"),
        );
    }
}
