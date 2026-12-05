//! End-to-end PolyMesh -> CompiledAsset compiler.
//!
//! Pipeline order:
//!   1. Hygiene & Normals (`compute_corner_normals` on intact n-gons, pivot shift)
//!   2. UV0 extract + non-destructive UV1 LSCM clone (with texel-grid snap & margin padding)
//!   3. Concave-safe triangulation (reflex-aware quads + ear-clipping n-gons)
//!   4. Pure-Rust MikkTSpace TANGENT grouped strictly WITHOUT UV1
//!   5. Procedural COLOR_0 RGBA8 vertex masks
//!   6. Quantized-key vertex welding -> CompiledPrimitive sorted by mat_id
//!   7. QEM LODs with UV0 transfer and freshly packed lightmap charts

use crate::collision::build_colliders;
use crate::hygiene::{
    aabb_vec3, canon_f32, compute_pivot_offset_zup, compute_vertex_masks, extract_sockets,
    merge_parts_zup, normalize_asset_name, shift_mesh_zup, srgb_rgba_to_linear, srgb_to_linear,
    triangulate_corners_safe, validate_mesh_inputs, zup_to_yup_dir, zup_to_yup_pos,
};
use crate::tangent::{compute_tangents, quant_dir_key, TriCornerInput};
use crate::{
    CompiledAsset, CompiledLod, CompiledMaterial, CompiledPrimitive, DiagLevel, Diagnostic,
    ExportProfile, UeExportConfig, UvMode,
};
use forma_core::invariants::MeshInvariants;
use forma_core::math::Vec3;
use forma_core::mesh::{edge_key, Material, PolyMesh};
use forma_core::ops::decimate_mesh;
use forma_core::scene::Scene;
use forma_core::units::Unit;
use forma_core::uv::unwrap_lscm;
use std::collections::{BTreeMap, BTreeSet, HashMap, VecDeque};
use std::sync::Arc;

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct VertexDedupKey {
    pos: [u32; 3],
    norm: [i32; 3],
    uv0: [u32; 2],
    uv1: [u32; 2],
    tan: [i32; 3],
    tan_sign: u8,
    color: [u8; 4],
}

#[derive(Clone)]
struct TriCorner {
    mat_id: u16,
    pos: [f32; 3],
    norm: [f32; 3],
    uv0: [f32; 2],
    uv1: [f32; 2],
    color: [u8; 4],
}

#[derive(Clone, Copy)]
struct Lod0Tri {
    mat_id: u16,
    island: u32,
    p: [[f32; 3]; 3],
    bb_min: [f32; 3],
    bb_max: [f32; 3],
    n: [f32; 3],
    cn: [[f32; 3]; 3],
    uv0: [[f32; 2]; 3],
}

/// Compile the active `Scene` according to `cfg` into a deterministic `CompiledAsset`.
/// When `merge_scene = true` (the default), merges all named scene parts and instances;
/// when `merge_scene = false`, exports only the last modified part.
pub fn compile_scene(scene: &Scene, cfg: &UeExportConfig) -> Result<CompiledAsset, String> {
    let names = scene.part_names();
    let inst_count = scene.total_instance_count();
    if names.is_empty() && inst_count == 0 {
        return Err("scene has no parts to compile".into());
    }
    if !cfg.merge_scene {
        if let Some(target_name) = scene.last_part_name() {
            let mesh = scene.get_part(target_name).map_err(|e| e.to_string())?;
            return compile_mesh(mesh, scene.unit, cfg);
        }
        if let Some(last_name) = names.last() {
            let mesh = scene.get_part(last_name).map_err(|e| e.to_string())?;
            return compile_mesh(mesh, scene.unit, cfg);
        }
        let merged = scene.merged_scene_mesh().map_err(|e| e.to_string())?;
        return compile_mesh(&merged, scene.unit, cfg);
    }
    let mut parts: Vec<(&str, &Arc<PolyMesh>)> = Vec::with_capacity(names.len());
    for n in &names {
        let m = scene.get_part(n).map_err(|e| e.to_string())?;
        parts.push((n.as_str(), m));
    }
    let normalize_parts = inst_count == 0 && parts.len() > 1;
    let merged = if inst_count == 0 {
        merge_parts_zup(&parts)?
    } else {
        scene.merged_scene_mesh().map_err(|e| e.to_string())?
    };
    compile_mesh_with_parts(&merged, scene.unit, cfg, &parts, normalize_parts)
}

fn material_name(name: &str) -> String {
    let prefix = if name.starts_with("MI_") { "MI_" } else { "M_" };
    normalize_asset_name(name, Some(prefix), false)
}

/// Compile a single immutable `PolyMesh` into a deterministic `CompiledAsset`.
pub fn compile_mesh(
    input: &PolyMesh,
    unit: Unit,
    cfg: &UeExportConfig,
) -> Result<CompiledAsset, String> {
    compile_mesh_with_parts(input, unit, cfg, &[], false)
}

fn compile_mesh_with_parts(
    input: &PolyMesh,
    unit: Unit,
    cfg: &UeExportConfig,
    parts: &[(&str, &Arc<PolyMesh>)],
    normalized_parts: bool,
) -> Result<CompiledAsset, String> {
    validate_mesh_inputs(input)?;
    let mut diags: Vec<Diagnostic> = Vec::new();
    let name = normalize_asset_name(&cfg.asset_name, cfg.name_prefix.as_deref(), cfg.prefix_sm);
    let scale = unit.meters_per_unit();

    // 1. Outward-winding normalization & strict solid invariant gate
    let mut work = input.clone();
    let flipped_mesh = work.ensure_outward_winding();
    if flipped_mesh {
        diags.push(Diagnostic {
            level: DiagLevel::Warn,
            code: "INWARD_WINDING".into(),
            message: "Input mesh had negative signed volume; flipped winding to outward CCW".into(),
        });
    }
    let inv = MeshInvariants::compute(&work);
    if inv.nan_verts > 0 {
        return Err("mesh contains non-finite vertex positions".into());
    }
    if inv.non_manifold_edges > 0 || inv.non_manifold_verts > 0 {
        return Err(format!(
            "strict solid check failed: non-manifold geometry (edges={}, verts={})",
            inv.non_manifold_edges, inv.non_manifold_verts
        ));
    }
    if inv.boundary_edges > 0 {
        return Err(format!(
            "strict solid check failed: open boundary ({} boundary edge(s))",
            inv.boundary_edges
        ));
    }
    if !inv.consistent_winding {
        return Err(
            "strict solid check failed: inconsistent face winding across shared edges".into(),
        );
    }
    if inv.has_negligible_volume() {
        return Err("strict solid check failed: zero or negligible solid volume".into());
    }

    // Physical scale diagnostics (< 1 cm or > 100 m)
    let (bb_min, bb_max) = aabb_vec3(&work.verts);
    let ext_m = [
        (bb_max.x - bb_min.x) * scale,
        (bb_max.y - bb_min.y) * scale,
        (bb_max.z - bb_min.z) * scale,
    ];
    let max_ext_m = ext_m[0].max(ext_m[1]).max(ext_m[2]);
    if !max_ext_m.is_finite() || max_ext_m <= 1e-9 {
        return Err("mesh has zero physical extent".into());
    }
    if max_ext_m < 0.01 {
        diags.push(Diagnostic {
            level: DiagLevel::Warn,
            code: "EXTENT_TOO_SMALL".into(),
            message: format!("Asset maximum extent {max_ext_m:.4} m (< 1 cm); verify units()"),
        });
    } else if max_ext_m > 100.0 {
        diags.push(Diagnostic {
            level: DiagLevel::Warn,
            code: "EXTENT_TOO_LARGE".into(),
            message: format!("Asset maximum extent {max_ext_m:.2} m (> 100 m); verify units()"),
        });
    }

    // Pivot shift in Z-up working copy
    let shift = compute_pivot_offset_zup(&work, cfg.pivot);
    shift_mesh_zup(&mut work, shift);

    // Ensure canonical linear-RGB material table + explicit Nanite translucency gate
    let fallback = Material::default();
    let source_materials = if work.materials.is_empty() {
        std::slice::from_ref(&fallback)
    } else {
        &work.materials[..]
    };
    let mut names = BTreeSet::new();
    let mut materials = Vec::with_capacity(source_materials.len());
    for (slot, material) in source_materials.iter().enumerate() {
        if material
            .color
            .iter()
            .chain(&material.emissive)
            .chain([
                &material.metallic,
                &material.roughness,
                &material.emissive_strength,
                &material.transmission,
                &material.ior,
            ])
            .any(|value| !value.is_finite())
        {
            return Err(format!(
                "material '{}' (slot {slot}) has a non-finite parameter",
                material.name
            ));
        }
        if cfg.profile == ExportProfile::Nanite
            && (material.color[3] < 1.0 || material.transmission > 0.0)
        {
            return Err(format!(
                "Nanite profile rejects translucent material '{}' (slot {slot}, alpha={:.3}, transmission={:.3})",
                material.name, material.color[3], material.transmission
            ));
        }

        let base = material_name(&material.name);
        let mut name = base.clone();
        let mut suffix = 1;
        while !names.insert(name.to_ascii_lowercase()) {
            name = format!("{base}_{suffix:02}");
            suffix += 1;
        }
        materials.push(CompiledMaterial {
            name,
            color: srgb_rgba_to_linear(material.color),
            metallic: canon_f32(material.metallic).clamp(0.0, 1.0),
            roughness: canon_f32(material.roughness).clamp(0.0, 1.0),
            emissive: material.emissive.map(srgb_to_linear),
            emissive_strength: material.emissive_strength.max(0.0),
            transmission: material.transmission.clamp(0.0, 1.0),
            ior: material.ior.clamp(1.0, 3.0),
            double_sided: material.double_sided,
        });
    }
    if cfg.profile == ExportProfile::Mobile && materials.len() > 2 {
        diags.push(Diagnostic {
            level: DiagLevel::Warn,
            code: "MOBILE_MATERIAL_BUDGET".into(),
            message: format!(
                "Mobile profile recommends <= 2 material slots (got {})",
                materials.len()
            ),
        });
    } else if materials.len() > 4 {
        diags.push(Diagnostic {
            level: DiagLevel::Warn,
            code: "MATERIAL_BUDGET".into(),
            message: format!(
                "Asset uses {} material slots (> 4 recommended budget)",
                materials.len()
            ),
        });
    }

    // Tier 2: Semantic sockets before decimation
    let sockets = extract_sockets(&work, &name, &cfg.socket_tags, unit);

    // Build colliders on LOD0 Z-up geometry
    let colliders = build_colliders(&work, &name, unit, &cfg.collision, &mut diags)?;

    // 2. Normals + UV0 + non-destructive UV1 on LOD0
    // The merged mesh and the scene's flattened instance path both append the
    // named parts' faces in scene order. Keep their authored corner normals
    // before projecting normals onto the lower LODs.
    let mut lod0_normals = Vec::with_capacity(work.faces.len());
    for (_, part) in parts {
        let mut normals = part.compute_corner_normals();
        if flipped_mesh ^ (normalized_parts && part.signed_volume() < 0.0) {
            for face in &mut normals {
                face.reverse();
                for n in face {
                    *n = -*n;
                }
            }
        }
        lod0_normals.extend(normals);
    }
    if lod0_normals.len() < work.faces.len() {
        lod0_normals.extend(
            work.compute_corner_normals()
                .into_iter()
                .skip(lod0_normals.len()),
        );
    }
    let uv0_faces = extract_or_unwrap_uv0(&work, scale, cfg, &mut diags)?;
    let uv1_faces = if let Some(res) = cfg.lightmap_res {
        Some(generate_uv1(&work, cfg.uv1_hard_angle_deg, res)?)
    } else {
        if cfg.profile != ExportProfile::Nanite {
            diags.push(Diagnostic {
                level: DiagLevel::Warn,
                code: "UV1_MISSING".into(),
                message: format!(
                    "{:?} profile expects lightmap UV1 (lightmap_res is None)",
                    cfg.profile
                ),
            });
        }
        None
    };
    // Tier 2: Procedural RGBA8 vertex masks
    let vert_colors = if cfg.vertex_masks {
        Some(compute_vertex_masks(&work))
    } else {
        None
    };

    // 3. Triangulate LOD0 into TriSoup
    let lod0_corners = build_tri_soup(
        &work,
        &lod0_normals,
        &uv0_faces,
        uv1_faces.as_deref(),
        vert_colors.as_deref(),
        scale,
    )?;
    let mut lod0_tris = collect_lod0_tris(&lod0_corners);
    if lod0_tris.is_empty() {
        return Err("mesh produced zero valid triangles".into());
    }
    if cfg.profile == ExportProfile::Mobile && lod0_tris.len() > 10_000 {
        diags.push(Diagnostic {
            level: DiagLevel::Warn,
            code: "MOBILE_TRI_BUDGET".into(),
            message: format!(
                "Mobile profile asset has {} LOD0 triangles (> 10,000 budget)",
                lod0_tris.len()
            ),
        });
    }
    assign_uv0_islands(&mut lod0_tris);
    let lod0_prims = weld_and_build_primitives(
        &lod0_corners,
        cfg.compute_tangents,
        cfg.lightmap_res.is_some(),
        cfg.vertex_masks,
    );
    if lod0_prims.is_empty() {
        return Err("mesh produced zero valid primitives".into());
    }
    if inv.components > 1 {
        let geometry: Vec<_> = lod0_prims
            .iter()
            .map(|prim| (prim.positions.as_slice(), prim.indices.as_slice()))
            .collect();
        let mut topology_diagnostics = Vec::new();
        crate::verify::check_render_mesh_topology_m(&name, &geometry, &mut topology_diagnostics);
        if let Some(diagnostic) = topology_diagnostics.into_iter().next() {
            return Err(format!("[{}] {}", diagnostic.code, diagnostic.message));
        }
    }
    let lod0_tri_count: usize = lod0_prims.iter().map(|p| p.indices.len() / 3).sum();

    let mut lods = vec![CompiledLod {
        level: 0,
        primitives: lod0_prims,
    }];

    // 4. Generate LOD1..LODk via decimate_mesh + LOD0 UV0 projection + independent non-overlapping UV1
    let mut lod_ratios: Vec<f32> = cfg
        .lods
        .iter()
        .copied()
        .filter(|&r| r.is_finite() && r > 0.0 && r < 0.999)
        .collect();
    lod_ratios.sort_by(|a, b| b.total_cmp(a));
    lod_ratios.dedup_by(|a, b| (*a - *b).abs() < 1e-4);
    lod_ratios.truncate(15);

    if cfg.profile == ExportProfile::Nanite {
        if !lod_ratios.is_empty() {
            diags.push(Diagnostic {
                level: DiagLevel::Info,
                code: "NANITE_LOD0_ONLY".into(),
                message: "Nanite profile omits LOD1+ chain (LOD0 only)".into(),
            });
            lod_ratios.clear();
        }
    } else if lod0_tri_count < 64 && !lod_ratios.is_empty() {
        diags.push(Diagnostic {
            level: DiagLevel::Info,
            code: "LOD_SKIPPED_LOW_POLY".into(),
            message: format!(
                "Skipped LOD1+ decimation because LOD0 has {lod0_tri_count} (< 64) triangles"
            ),
        });
        lod_ratios.clear();
    }

    let uv0_packed = cfg.uv_mode != UvMode::BoxProj;
    let mut next_lod_level = 1u8;
    let mut prev_lod_tris = lod0_tri_count;
    for &ratio in &lod_ratios {
        let dec = match decimate_mesh(&work, ratio as f64, None, 0) {
            Ok(m) => m,
            Err(e) => {
                diags.push(Diagnostic {
                    level: DiagLevel::Warn,
                    code: "LOD_DECIMATE_FALLBACK".into(),
                    message: format!("LOD{} decimation skipped: {e}", next_lod_level),
                });
                continue;
            }
        };
        let dec_raw_tris: usize = dec
            .faces
            .iter()
            .map(|f| f.verts.len().saturating_sub(2))
            .sum();
        if dec_raw_tris >= prev_lod_tris {
            continue;
        }
        let dec_normals = dec.compute_corner_normals();
        let dec_uv1_faces = if let Some(res) = cfg.lightmap_res {
            Some(generate_uv1(&dec, cfg.uv1_hard_angle_deg, res)?)
        } else {
            None
        };
        let dec_colors = if cfg.vertex_masks {
            Some(compute_vertex_masks(&dec))
        } else {
            None
        };
        let dec_corners = build_tri_soup_projected(
            &dec,
            &dec_normals,
            dec_uv1_faces.as_deref(),
            dec_colors.as_deref(),
            &lod0_tris,
            scale,
            uv0_packed,
        );
        if dec_corners.is_empty() {
            continue;
        }
        let dec_prims = weld_and_build_primitives(
            &dec_corners,
            cfg.compute_tangents,
            cfg.lightmap_res.is_some(),
            cfg.vertex_masks,
        );
        if dec_prims.is_empty() {
            continue;
        }
        let cur_tris: usize = dec_prims.iter().map(|p| p.indices.len() / 3).sum();
        if cur_tris == 0 || cur_tris >= prev_lod_tris {
            continue;
        }
        prev_lod_tris = cur_tris;
        lods.push(CompiledLod {
            level: next_lod_level,
            primitives: dec_prims,
        });
        next_lod_level = next_lod_level.saturating_add(1);
    }

    Ok(CompiledAsset {
        name,
        materials,
        lods,
        colliders,
        sockets,
        diagnostics: diags,
    })
}

fn box_project_face(mesh: &PolyMesh, fi: usize, uv_scale: f64) -> Vec<[f32; 2]> {
    let f = &mesh.faces[fi];
    let n = mesh.face_normal(fi);
    let ax = n.x.abs();
    let ay = n.y.abs();
    let az = n.z.abs();
    f.verts
        .iter()
        .map(|&vi| {
            let p = mesh.verts[vi] * uv_scale;
            let (u, v) = if az >= ax && az >= ay {
                // Horizontal Z-facing slab: world XY
                (p.x, p.y)
            } else if ax >= ay {
                // X-facing wall: Y horizontal, -Z vertical (glTF +V downward)
                (if n.x >= 0.0 { p.y } else { -p.y }, -p.z)
            } else {
                // Y-facing wall: X horizontal, -Z vertical (glTF +V downward)
                (if n.y >= 0.0 { -p.x } else { p.x }, -p.z)
            };
            [canon_f32(u as f32), canon_f32(v as f32)]
        })
        .collect()
}

fn extract_or_unwrap_uv0(
    mesh: &PolyMesh,
    scale: f64,
    cfg: &UeExportConfig,
    diags: &mut Vec<Diagnostic>,
) -> Result<Vec<Vec<[f32; 2]>>, String> {
    let face_has_uvs =
        |f: &forma_core::mesh::Face| -> bool { f.uvs.len() == f.verts.len() && !f.uvs.is_empty() };
    let all_present = mesh.faces.iter().all(face_has_uvs);
    let copy_existing = || -> Vec<Vec<[f32; 2]>> {
        mesh.faces
            .iter()
            .map(|f| {
                f.uvs
                    .iter()
                    .map(|&[u, v]| [canon_f32(u), canon_f32(v)])
                    .collect()
            })
            .collect()
    };
    let uv_scale = scale * (cfg.uv_units_per_meter.max(1e-4) as f64);

    match cfg.uv_mode {
        UvMode::Preserve => {
            if all_present {
                return Ok(copy_existing());
            }
            let mut missing = 0usize;
            let out: Vec<Vec<[f32; 2]>> = mesh
                .faces
                .iter()
                .enumerate()
                .map(|(fi, f)| {
                    if face_has_uvs(f) {
                        f.uvs
                            .iter()
                            .map(|&[u, v]| [canon_f32(u), canon_f32(v)])
                            .collect()
                    } else {
                        missing += 1;
                        box_project_face(mesh, fi, uv_scale)
                    }
                })
                .collect();
            diags.push(Diagnostic {
                level: DiagLevel::Info,
                code: "UV0_PRESERVE_FALLBACK".into(),
                message: format!(
                    "uv_mode=preserve fell back to box UV0 on {missing}/{} face(s) missing UVs",
                    mesh.faces.len()
                ),
            });
            return Ok(out);
        }
        UvMode::Auto if all_present => {
            return Ok(copy_existing());
        }
        UvMode::BoxProj => {
            let out: Vec<Vec<[f32; 2]>> = (0..mesh.faces.len())
                .map(|fi| box_project_face(mesh, fi, uv_scale))
                .collect();
            diags.push(Diagnostic {
                level: DiagLevel::Info,
                code: "UV0_BOX".into(),
                message: format!(
                    "Generated world-scale box UV0 ({:.2} UV/m)",
                    cfg.uv_units_per_meter
                ),
            });
            return Ok(out);
        }
        _ => {}
    }

    let mut tmp = mesh.clone();
    let stats = unwrap_lscm(&mut tmp, cfg.uv0_angle_deg, cfg.uv0_margin)?;
    diags.push(Diagnostic {
        level: DiagLevel::Info,
        code: "UV0_AUTO".into(),
        message: format!(
            "Generated UV0 ({} charts, {:.1}% util, {:.3} stretch)",
            stats.charts,
            stats.utilization * 100.0,
            stats.mean_stretch
        ),
    });
    Ok(tmp
        .faces
        .into_iter()
        .map(|f| {
            f.uvs
                .into_iter()
                .map(|[u, v]| [canon_f32(u), canon_f32(v)])
                .collect()
        })
        .collect())
}

#[inline]
fn uv_orient2d(a: [f64; 2], b: [f64; 2], c: [f64; 2]) -> f64 {
    (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
}

fn uv_tri2d_strict_overlap(mut a: [[f64; 2]; 3], mut b: [[f64; 2]; 3]) -> bool {
    let area_a = uv_orient2d(a[0], a[1], a[2]);
    if area_a.abs() <= 1e-12 {
        return false;
    }
    if area_a < 0.0 {
        a.swap(1, 2);
    }
    let area_b = uv_orient2d(b[0], b[1], b[2]);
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
            let d_cur = uv_orient2d(p, q, cur);
            let d_nxt = uv_orient2d(p, q, nxt);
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
    (0.5 * inter_area2.abs()) > 1e-10
}

struct Uv1Chart {
    faces: Vec<usize>,
    face_uvs: Vec<Vec<[f64; 2]>>,
    min_u: f64,
    min_v: f64,
    w: f64,
    h: f64,
}

fn chart_has_inversion_or_overlap(
    mesh: &PolyMesh,
    faces: &[usize],
    face_uvs: &[Vec<[f64; 2]>],
) -> bool {
    let mut tris: Vec<([f64; 4], [[f64; 2]; 3])> = Vec::with_capacity(faces.len() * 2);
    for (lfi, &fi) in faces.iter().enumerate() {
        let uvs = &face_uvs[lfi];
        let fv = &mesh.faces[fi].verts;
        for [c0, c1, c2] in triangulate_corners_safe(mesh, fi) {
            let a3 = 0.5
                * (mesh.verts[fv[c1]] - mesh.verts[fv[c0]])
                    .cross(mesh.verts[fv[c2]] - mesh.verts[fv[c0]])
                    .len();
            let t2 = [uvs[c0], uvs[c1], uvs[c2]];
            let sa = 0.5 * uv_orient2d(t2[0], t2[1], t2[2]);
            if !sa.is_finite() || (a3 > 1e-12 && sa <= 1e-12) || (a3 <= 1e-12 && sa < -1e-12) {
                return true;
            }
            if sa > 1e-12 {
                let minx = t2[0][0].min(t2[1][0]).min(t2[2][0]);
                let maxx = t2[0][0].max(t2[1][0]).max(t2[2][0]);
                let miny = t2[0][1].min(t2[1][1]).min(t2[2][1]);
                let maxy = t2[0][1].max(t2[1][1]).max(t2[2][1]);
                tris.push(([minx, miny, maxx, maxy], t2));
            }
        }
    }
    if tris.len() < 2 {
        return false;
    }
    if tris.len() <= 24 {
        for i in 0..tris.len() {
            for j in (i + 1)..tris.len() {
                let (ba, ta) = &tris[i];
                let (bb, tb) = &tris[j];
                if ba[2] <= bb[0] || bb[2] <= ba[0] || ba[3] <= bb[1] || bb[3] <= ba[1] {
                    continue;
                }
                if uv_tri2d_strict_overlap(*ta, *tb) {
                    return true;
                }
            }
        }
        return false;
    }

    let mut gx0 = f64::INFINITY;
    let mut gy0 = f64::INFINITY;
    let mut gx1 = f64::NEG_INFINITY;
    let mut gy1 = f64::NEG_INFINITY;
    for (bb, _) in &tris {
        gx0 = gx0.min(bb[0]);
        gy0 = gy0.min(bb[1]);
        gx1 = gx1.max(bb[2]);
        gy1 = gy1.max(bb[3]);
    }
    let sx = (gx1 - gx0).max(1e-9);
    let sy = (gy1 - gy0).max(1e-9);
    let mut cells: Vec<Vec<usize>> = vec![Vec::new(); 64];
    for (ti, (bb, _)) in tris.iter().enumerate() {
        let x0 = (((bb[0] - gx0) / sx) * 8.0).floor().clamp(0.0, 7.0) as usize;
        let x1 = (((bb[2] - gx0) / sx) * 8.0).floor().clamp(0.0, 7.0) as usize;
        let y0 = (((bb[1] - gy0) / sy) * 8.0).floor().clamp(0.0, 7.0) as usize;
        let y1 = (((bb[3] - gy0) / sy) * 8.0).floor().clamp(0.0, 7.0) as usize;
        for gy in y0..=y1 {
            for gx in x0..=x1 {
                cells[gy * 8 + gx].push(ti);
            }
        }
    }
    for cell in &cells {
        for ii in 0..cell.len() {
            let i = cell[ii];
            for &j in cell.iter().skip(ii + 1) {
                let (ba, ta) = &tris[i];
                let (bb, tb) = &tris[j];
                if ba[2] <= bb[0] || bb[2] <= ba[0] || ba[3] <= bb[1] || bb[3] <= ba[1] {
                    continue;
                }
                if uv_tri2d_strict_overlap(*ta, *tb) {
                    return true;
                }
            }
        }
    }
    false
}

fn project_single_face_uv(mesh: &PolyMesh, fi: usize, density: f64) -> Vec<[f64; 2]> {
    let n = mesh.face_normal(fi);
    let n_dir = if n.len_sq() > 1e-18 {
        n.normalized()
    } else {
        Vec3::Z
    };
    let up = if n_dir.z.abs() < 0.9 {
        Vec3::Z
    } else {
        Vec3::X
    };
    let t1 = up.cross(n_dir).normalized();
    let t2 = n_dir.cross(t1).normalized();
    let s = density.max(1e-4);
    mesh.faces[fi]
        .verts
        .iter()
        .map(|&vi| {
            let p = mesh.verts[vi];
            [p.dot(t1) * s, p.dot(t2) * s]
        })
        .collect()
}

type UvChartFaces = (Vec<usize>, Vec<Vec<[f64; 2]>>);

fn split_connected_uv_components(
    items: Vec<(usize, Vec<[f64; 2]>)>,
    face_nbrs: &[Vec<usize>],
) -> Vec<UvChartFaces> {
    let idx_map: HashMap<usize, usize> = items
        .iter()
        .enumerate()
        .map(|(li, (fi, _))| (*fi, li))
        .collect();
    let mut seen = vec![false; items.len()];
    let mut out = Vec::new();
    let mut q = VecDeque::new();
    for start in 0..items.len() {
        if seen[start] {
            continue;
        }
        seen[start] = true;
        q.push_back(start);
        let mut faces = Vec::new();
        let mut uvs = Vec::new();
        while let Some(li) = q.pop_front() {
            let (fi, ref fuv) = items[li];
            faces.push(fi);
            uvs.push(fuv.clone());
            for &nb_fi in &face_nbrs[fi] {
                if let Some(&nb_li) = idx_map.get(&nb_fi) {
                    if !seen[nb_li] {
                        seen[nb_li] = true;
                        q.push_back(nb_li);
                    }
                }
            }
        }
        out.push((faces, uvs));
    }
    out
}

#[derive(Clone, Copy)]
struct PackRect {
    x: f64,
    y: f64,
    w: f64,
    h: f64,
}

#[derive(Clone, Copy)]
enum UvPackHeur {
    Bssf,
    Blsf,
    Baf,
}

fn try_pack_uv1_single(
    sizes: &[(f64, f64)],
    order: &[usize],
    heur: UvPackHeur,
    scale: f64,
    bin: f64,
    gutter: f64,
) -> Option<Vec<(f64, f64, bool)>> {
    let mut free = vec![PackRect {
        x: 0.0,
        y: 0.0,
        w: bin,
        h: bin,
    }];
    let mut placed = vec![(0.0, 0.0, false); sizes.len()];

    for &idx in order {
        let w = sizes[idx].0 * scale;
        let h = sizes[idx].1 * scale;
        let mut best: Option<(f64, f64, f64, f64, f64, f64, bool)> = None;
        for rot in [false, true] {
            let (rw, rh) = if rot { (h, w) } else { (w, h) };
            let cw = rw + gutter;
            let ch = rh + gutter;
            for fr in &free {
                if cw > fr.w + 1e-9 || ch > fr.h + 1e-9 {
                    continue;
                }
                let (p1, p2) = match heur {
                    UvPackHeur::Bssf => ((fr.w - cw).min(fr.h - ch), (fr.w - cw).max(fr.h - ch)),
                    UvPackHeur::Blsf => ((fr.w - cw).max(fr.h - ch), (fr.w - cw).min(fr.h - ch)),
                    UvPackHeur::Baf => (fr.w * fr.h - cw * ch, (fr.w - cw).min(fr.h - ch)),
                };
                if best.is_none_or(|(bp1, bp2, ..)| {
                    p1 < bp1 - 1e-9 || ((p1 - bp1).abs() <= 1e-9 && p2 < bp2)
                }) {
                    best = Some((p1, p2, fr.x, fr.y, cw, ch, rot));
                }
            }
        }
        let (_, _, px, py, pw, ph, rot) = best?;
        placed[idx] = (px, py, rot);

        let mut next_free = Vec::with_capacity(free.len() + 4);
        for fr in &free {
            if px >= fr.x + fr.w - 1e-9
                || px + pw <= fr.x + 1e-9
                || py >= fr.y + fr.h - 1e-9
                || py + ph <= fr.y + 1e-9
            {
                next_free.push(*fr);
                continue;
            }
            if px > fr.x + 1e-9 {
                next_free.push(PackRect {
                    x: fr.x,
                    y: fr.y,
                    w: px - fr.x,
                    h: fr.h,
                });
            }
            if px + pw < fr.x + fr.w - 1e-9 {
                next_free.push(PackRect {
                    x: px + pw,
                    y: fr.y,
                    w: (fr.x + fr.w) - (px + pw),
                    h: fr.h,
                });
            }
            if py > fr.y + 1e-9 {
                next_free.push(PackRect {
                    x: fr.x,
                    y: fr.y,
                    w: fr.w,
                    h: py - fr.y,
                });
            }
            if py + ph < fr.y + fr.h - 1e-9 {
                next_free.push(PackRect {
                    x: fr.x,
                    y: py + ph,
                    w: fr.w,
                    h: (fr.y + fr.h) - (py + ph),
                });
            }
        }
        let mut pruned = Vec::with_capacity(next_free.len());
        for i in 0..next_free.len() {
            let a = next_free[i];
            if a.w < 1e-6 || a.h < 1e-6 {
                continue;
            }
            let contained = (0..next_free.len()).any(|j| {
                if i == j {
                    return false;
                }
                let b = next_free[j];
                a.x >= b.x - 1e-9
                    && a.y >= b.y - 1e-9
                    && a.x + a.w <= b.x + b.w + 1e-9
                    && a.y + a.h <= b.y + b.h + 1e-9
            });
            if !contained {
                pruned.push(a);
            }
        }
        free = pruned;
    }
    Some(placed)
}

fn try_pack_uv1(
    sizes: &[(f64, f64)],
    scale: f64,
    usable: f64,
    gutter: f64,
) -> Option<Vec<(f64, f64, bool)>> {
    let n = sizes.len();
    let bin = usable + gutter;

    let mut ord_max: Vec<usize> = (0..n).collect();
    ord_max.sort_by(|&a, &b| {
        sizes[b]
            .0
            .max(sizes[b].1)
            .total_cmp(&sizes[a].0.max(sizes[a].1))
            .then_with(|| (sizes[b].0 * sizes[b].1).total_cmp(&(sizes[a].0 * sizes[a].1)))
    });
    let mut ord_area: Vec<usize> = (0..n).collect();
    ord_area.sort_by(|&a, &b| (sizes[b].0 * sizes[b].1).total_cmp(&(sizes[a].0 * sizes[a].1)));
    let mut ord_perim: Vec<usize> = (0..n).collect();
    ord_perim.sort_by(|&a, &b| (sizes[b].0 + sizes[b].1).total_cmp(&(sizes[a].0 + sizes[a].1)));
    let mut ord_diff: Vec<usize> = (0..n).collect();
    ord_diff.sort_by(|&a, &b| {
        (sizes[b].0 - sizes[b].1)
            .abs()
            .total_cmp(&(sizes[a].0 - sizes[a].1).abs())
            .then_with(|| (sizes[b].0 * sizes[b].1).total_cmp(&(sizes[a].0 * sizes[a].1)))
    });

    for ord in [&ord_max, &ord_area, &ord_perim, &ord_diff] {
        for heur in [UvPackHeur::Bssf, UvPackHeur::Blsf, UvPackHeur::Baf] {
            if let Some(p) = try_pack_uv1_single(sizes, ord, heur, scale, bin, gutter) {
                return Some(p);
            }
        }
    }
    None
}

fn generate_uv1(
    mesh: &PolyMesh,
    hard_angle_deg: f64,
    res: u32,
) -> Result<Vec<Vec<[f32; 2]>>, String> {
    if !matches!(res, 64 | 128 | 256 | 512) {
        return Err("lightmap resolution must be 64, 128, 256 or 512".into());
    }
    let target_gutter = 4.0f64 / (res as f64);
    let pack_gutter = target_gutter + 2e-5;
    let outer_pad = (1.0f64 / (res as f64)).clamp(1e-4, 0.05);
    let usable = (1.0 - 2.0 * outer_pad).max(0.2);

    let mut tmp = mesh.clone();
    let _stats = unwrap_lscm(&mut tmp, hard_angle_deg, (target_gutter as f32).min(0.05))?;

    let nf = tmp.faces.len();
    let mut edge_faces: BTreeMap<(usize, usize), Vec<usize>> = BTreeMap::new();
    let mut face_nbrs: Vec<Vec<usize>> = vec![Vec::new(); nf];
    for (fi, f) in tmp.faces.iter().enumerate() {
        let k = f.verts.len();
        for i in 0..k {
            edge_faces
                .entry(edge_key(f.verts[i], f.verts[(i + 1) % k]))
                .or_default()
                .push(fi);
        }
    }

    let mut parent: Vec<usize> = (0..nf).collect();
    fn uf_find(p: &mut [usize], mut x: usize) -> usize {
        while p[x] != x {
            p[x] = p[p[x]];
            x = p[x];
        }
        x
    }
    let face_vert_uv = |fi: usize, vi: usize| -> Option<[f32; 2]> {
        let f = &tmp.faces[fi];
        f.verts
            .iter()
            .position(|&v| v == vi)
            .and_then(|ci| f.uvs.get(ci).copied())
    };
    for (&(a, b), fis) in &edge_faces {
        if fis.len() != 2 {
            continue;
        }
        let (f0, f1) = (fis[0], fis[1]);
        face_nbrs[f0].push(f1);
        face_nbrs[f1].push(f0);
        if let (Some(u0a), Some(u1a), Some(u0b), Some(u1b)) = (
            face_vert_uv(f0, a),
            face_vert_uv(f1, a),
            face_vert_uv(f0, b),
            face_vert_uv(f1, b),
        ) {
            let da = (u0a[0] - u1a[0]).powi(2) + (u0a[1] - u1a[1]).powi(2);
            let db = (u0b[0] - u1b[0]).powi(2) + (u0b[1] - u1b[1]).powi(2);
            if da < 1e-8 && db < 1e-8 {
                let ra = uf_find(&mut parent, f0);
                let rb = uf_find(&mut parent, f1);
                if ra != rb {
                    parent[rb] = ra;
                }
            }
        }
    }

    // Estimate average atlas UV density for single-face re-projection fallback
    let mut sum_uv_a = 0.0f64;
    let mut sum_3d_a = 0.0f64;
    for fi in 0..nf {
        let fv = &tmp.faces[fi].verts;
        let uvs = &tmp.faces[fi].uvs;
        for [c0, c1, c2] in triangulate_corners_safe(&tmp, fi) {
            let a3 = 0.5
                * (tmp.verts[fv[c1]] - tmp.verts[fv[c0]])
                    .cross(tmp.verts[fv[c2]] - tmp.verts[fv[c0]])
                    .len();
            let au = 0.5
                * uv_orient2d(
                    [uvs[c0][0] as f64, uvs[c0][1] as f64],
                    [uvs[c1][0] as f64, uvs[c1][1] as f64],
                    [uvs[c2][0] as f64, uvs[c2][1] as f64],
                );
            if a3 > 1e-12 && au > 1e-12 {
                sum_3d_a += a3;
                sum_uv_a += au;
            }
        }
    }
    let avg_density = if sum_3d_a > 1e-12 && sum_uv_a > 1e-12 {
        (sum_uv_a / sum_3d_a).sqrt()
    } else {
        1.0
    };

    let mut grouped: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    for fi in 0..nf {
        grouped
            .entry(uf_find(&mut parent, fi))
            .or_default()
            .push(fi);
    }

    // Ensure every chart is inversion-free and overlap-free before packing
    let mut pending: VecDeque<UvChartFaces> = grouped
        .into_values()
        .map(|fl| {
            let uvs = fl
                .iter()
                .map(|&fi| {
                    tmp.faces[fi]
                        .uvs
                        .iter()
                        .map(|&[u, v]| [u as f64, v as f64])
                        .collect()
                })
                .collect();
            (fl, uvs)
        })
        .collect();

    let mut charts: Vec<Uv1Chart> = Vec::with_capacity(pending.len());
    while let Some((faces, mut face_uvs)) = pending.pop_front() {
        if chart_has_inversion_or_overlap(&tmp, &faces, &face_uvs) {
            if faces.len() > 1 {
                let mut bb_min = Vec3::splat(f64::INFINITY);
                let mut bb_max = Vec3::splat(f64::NEG_INFINITY);
                let mut centroids = Vec::with_capacity(faces.len());
                for &fi in &faces {
                    let c = tmp.face_centroid(fi);
                    bb_min = bb_min.min(c);
                    bb_max = bb_max.max(c);
                    centroids.push(c);
                }
                let ext = bb_max - bb_min;
                let axis = if ext.x >= ext.y && ext.x >= ext.z {
                    0
                } else if ext.y >= ext.z {
                    1
                } else {
                    2
                };
                let mid = 0.5 * (bb_min.to_array()[axis] + bb_max.to_array()[axis]);
                let mut left = Vec::new();
                let mut right = Vec::new();
                for (lfi, (&fi, uv)) in faces.iter().zip(face_uvs).enumerate() {
                    if centroids[lfi].to_array()[axis] <= mid {
                        left.push((fi, uv));
                    } else {
                        right.push((fi, uv));
                    }
                }
                if left.is_empty() || right.is_empty() {
                    let mut all: Vec<(usize, Vec<[f64; 2]>)> =
                        left.into_iter().chain(right).collect();
                    let half = all.len() / 2;
                    right = all.split_off(half);
                    left = all;
                }
                for side in [left, right] {
                    for comp in split_connected_uv_components(side, &face_nbrs) {
                        pending.push_back(comp);
                    }
                }
                continue;
            }
            // Single-face fallback: isometric tangent-plane projection
            face_uvs[0] = project_single_face_uv(&tmp, faces[0], avg_density);
        }

        let mut min_u = f64::INFINITY;
        let mut max_u = f64::NEG_INFINITY;
        let mut min_v = f64::INFINITY;
        let mut max_v = f64::NEG_INFINITY;
        for fuv in &face_uvs {
            for &[u, v] in fuv {
                min_u = min_u.min(u);
                max_u = max_u.max(u);
                min_v = min_v.min(v);
                max_v = max_v.max(v);
            }
        }
        charts.push(Uv1Chart {
            faces,
            face_uvs,
            min_u,
            min_v,
            w: (max_u - min_u).max(1e-5),
            h: (max_v - min_v).max(1e-5),
        });
    }

    let sizes: Vec<(f64, f64)> = charts.iter().map(|c| (c.w, c.h)).collect();
    let sum_area: f64 = sizes.iter().map(|(w, h)| w * h).sum();
    let max_dim: f64 = sizes.iter().map(|(w, h)| w.max(*h)).fold(1e-5, f64::max);
    let s_hi = (usable / max_dim).min((usable * usable / sum_area.max(1e-12)).sqrt()) * 1.05;
    let s_tiny = (usable / max_dim) * 1e-4;

    let mut lo = s_tiny;
    let mut hi = s_hi.max(lo * 1.1);
    let mut best_pack = try_pack_uv1(&sizes, lo, usable, pack_gutter).ok_or_else(|| {
        format!(
            "cannot pack {} lightmap charts with a four-texel gutter at {res}x{res}; increase --lightmap-res or split the mesh",
            charts.len()
        )
    })?;
    let mut best_scale = lo;

    for _ in 0..28 {
        let mid = 0.5 * (lo + hi);
        if let Some(p) = try_pack_uv1(&sizes, mid, usable, pack_gutter) {
            best_pack = p;
            best_scale = mid;
            lo = mid;
        } else {
            hi = mid;
        }
    }

    let mut out = vec![Vec::new(); nf];
    for (ci, chart) in charts.iter().enumerate() {
        let (ox, oy, rot) = best_pack[ci];
        for (lfi, &fi) in chart.faces.iter().enumerate() {
            out[fi] = chart.face_uvs[lfi]
                .iter()
                .map(|&[u, v]| {
                    let lu = u - chart.min_u;
                    let lv = v - chart.min_v;
                    let (ru, rv) = if rot {
                        (lv * best_scale, (chart.w - lu) * best_scale)
                    } else {
                        (lu * best_scale, lv * best_scale)
                    };
                    [
                        canon_f32((outer_pad + ox + ru) as f32),
                        canon_f32((outer_pad + oy + rv) as f32),
                    ]
                })
                .collect();
        }
    }
    Ok(out)
}

fn build_tri_soup(
    mesh: &PolyMesh,
    normals: &[Vec<Vec3>],
    uv0_faces: &[Vec<[f32; 2]>],
    uv1_faces: Option<&[Vec<[f32; 2]>]>,
    vert_colors: Option<&[[u8; 4]]>,
    scale: f64,
) -> Result<Vec<TriCorner>, String> {
    let mut corners = Vec::with_capacity(mesh.faces.len() * 6);
    for (fi, f) in mesh.faces.iter().enumerate() {
        let uv0_f = uv0_faces
            .get(fi)
            .filter(|us| us.len() == f.verts.len())
            .ok_or_else(|| format!("UV0 corner count mismatch on face {fi}"))?;
        let uv1_f = match uv1_faces {
            Some(fs) => Some(
                fs.get(fi)
                    .filter(|us| us.len() == f.verts.len())
                    .ok_or_else(|| format!("UV1 corner count mismatch on face {fi}"))?,
            ),
            None => None,
        };
        let tris = triangulate_corners_safe(mesh, fi);
        for [c0, c1, c2] in tris {
            let p0 = zup_to_yup_pos(mesh.verts[f.verts[c0]], scale);
            let p1 = zup_to_yup_pos(mesh.verts[f.verts[c1]], scale);
            let p2 = zup_to_yup_pos(mesh.verts[f.verts[c2]], scale);
            let ab = [
                f64::from(p1[0] - p0[0]),
                f64::from(p1[1] - p0[1]),
                f64::from(p1[2] - p0[2]),
            ];
            let ac = [
                f64::from(p2[0] - p0[0]),
                f64::from(p2[1] - p0[1]),
                f64::from(p2[2] - p0[2]),
            ];
            let cx = ab[1] * ac[2] - ab[2] * ac[1];
            let cy = ab[2] * ac[0] - ab[0] * ac[2];
            let cz = ab[0] * ac[1] - ab[1] * ac[0];
            if cx * cx + cy * cy + cz * cz <= 1e-24 {
                continue;
            }
            for (ci, pos) in [(c0, p0), (c1, p1), (c2, p2)] {
                let vi = f.verts[ci];
                let n = normals
                    .get(fi)
                    .and_then(|ns| ns.get(ci))
                    .copied()
                    .unwrap_or_else(|| mesh.face_normal(fi));
                let norm = zup_to_yup_dir(n);
                let uv0 = uv0_f[ci];
                let uv1 = uv1_f.map_or([0.0, 0.0], |us| us[ci]);
                let color = vert_colors
                    .and_then(|cs| cs.get(vi))
                    .copied()
                    .unwrap_or([255, 255, 255, 255]);
                corners.push(TriCorner {
                    mat_id: f.mat_id,
                    pos,
                    norm,
                    uv0,
                    uv1,
                    color,
                });
            }
        }
    }
    Ok(corners)
}

fn collect_lod0_tris(corners: &[TriCorner]) -> Vec<Lod0Tri> {
    let mut out = Vec::with_capacity(corners.len() / 3);
    for chunk in corners.chunks_exact(3) {
        let a = chunk[0].pos;
        let b = chunk[1].pos;
        let c = chunk[2].pos;
        let ab = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
        let ac = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
        let nx = ab[1] * ac[2] - ab[2] * ac[1];
        let ny = ab[2] * ac[0] - ab[0] * ac[2];
        let nz = ab[0] * ac[1] - ab[1] * ac[0];
        let len = (nx * nx + ny * ny + nz * nz).sqrt().max(1e-12);
        let bb_min = [
            a[0].min(b[0]).min(c[0]),
            a[1].min(b[1]).min(c[1]),
            a[2].min(b[2]).min(c[2]),
        ];
        let bb_max = [
            a[0].max(b[0]).max(c[0]),
            a[1].max(b[1]).max(c[1]),
            a[2].max(b[2]).max(c[2]),
        ];
        out.push(Lod0Tri {
            mat_id: chunk[0].mat_id,
            island: 0,
            p: [a, b, c],
            bb_min,
            bb_max,
            n: [nx / len, ny / len, nz / len],
            cn: [chunk[0].norm, chunk[1].norm, chunk[2].norm],
            uv0: [chunk[0].uv0, chunk[1].uv0, chunk[2].uv0],
        });
    }
    out
}

/// Group `LOD0` triangles into UV0 islands via union-find over shared `(mat_id, pos, uv0)` corners
/// so LOD decimation never interpolates UVs across a chart boundary.
fn assign_uv0_islands(tris: &mut [Lod0Tri]) {
    let nt = tris.len();
    if nt == 0 {
        return;
    }
    let mut parent: Vec<usize> = (0..nt).collect();
    fn find(p: &mut [usize], mut x: usize) -> usize {
        while p[x] != x {
            p[x] = p[p[x]];
            x = p[x];
        }
        x
    }
    let unite = |p: &mut [usize], a: usize, b: usize| {
        let ra = find(p, a);
        let rb = find(p, b);
        if ra != rb {
            p[rb] = ra;
        }
    };

    type SeamVertKey = (u16, [i64; 3], [i64; 2]);
    let mut seam_vert_map: BTreeMap<SeamVertKey, usize> = BTreeMap::new();
    for (ti, t) in tris.iter().enumerate() {
        for k in 0..3 {
            let key = (
                t.mat_id,
                [
                    (t.p[k][0] as f64 * 1e4).round() as i64,
                    (t.p[k][1] as f64 * 1e4).round() as i64,
                    (t.p[k][2] as f64 * 1e4).round() as i64,
                ],
                [
                    (t.uv0[k][0] as f64 * 1e4).round() as i64,
                    (t.uv0[k][1] as f64 * 1e4).round() as i64,
                ],
            );
            if let Some(&first_ti) = seam_vert_map.get(&key) {
                unite(&mut parent, first_ti, ti);
            } else {
                seam_vert_map.insert(key, ti);
            }
        }
    }

    let mut root_to_id: BTreeMap<usize, u32> = BTreeMap::new();
    for (ti, tri) in tris.iter_mut().enumerate() {
        let r = find(&mut parent, ti);
        let next_id = root_to_id.len() as u32;
        let id = *root_to_id.entry(r).or_insert(next_id);
        tri.island = id;
    }
}

fn closest_point_barycentric(p: [f32; 3], tri: [[f32; 3]; 3]) -> (f32, [f32; 3]) {
    let a = [tri[0][0] as f64, tri[0][1] as f64, tri[0][2] as f64];
    let b = [tri[1][0] as f64, tri[1][1] as f64, tri[1][2] as f64];
    let c = [tri[2][0] as f64, tri[2][1] as f64, tri[2][2] as f64];
    let q = [p[0] as f64, p[1] as f64, p[2] as f64];
    let ab = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
    let ac = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
    let ap = [q[0] - a[0], q[1] - a[1], q[2] - a[2]];

    let dot = |u: [f64; 3], v: [f64; 3]| u[0] * v[0] + u[1] * v[1] + u[2] * v[2];
    let d1 = dot(ab, ap);
    let d2 = dot(ac, ap);
    if d1 <= 0.0 && d2 <= 0.0 {
        let d2sq = dot(ap, ap) as f32;
        return (d2sq, [1.0, 0.0, 0.0]);
    }
    let bp = [q[0] - b[0], q[1] - b[1], q[2] - b[2]];
    let d3 = dot(ab, bp);
    let d4 = dot(ac, bp);
    if d3 >= 0.0 && d4 <= d3 {
        let d2sq = dot(bp, bp) as f32;
        return (d2sq, [0.0, 1.0, 0.0]);
    }
    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        let v = d1 / (d1 - d3);
        let cp = [
            a[0] + ab[0] * v - q[0],
            a[1] + ab[1] * v - q[1],
            a[2] + ab[2] * v - q[2],
        ];
        return (dot(cp, cp) as f32, [(1.0 - v) as f32, v as f32, 0.0]);
    }
    let cp_v = [q[0] - c[0], q[1] - c[1], q[2] - c[2]];
    let d5 = dot(ab, cp_v);
    let d6 = dot(ac, cp_v);
    if d6 >= 0.0 && d5 <= d6 {
        let d2sq = dot(cp_v, cp_v) as f32;
        return (d2sq, [0.0, 0.0, 1.0]);
    }
    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        let w = d2 / (d2 - d6);
        let pt = [
            a[0] + ac[0] * w - q[0],
            a[1] + ac[1] * w - q[1],
            a[2] + ac[2] * w - q[2],
        ];
        return (dot(pt, pt) as f32, [(1.0 - w) as f32, 0.0, w as f32]);
    }
    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
        let w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
        let bc = [c[0] - b[0], c[1] - b[1], c[2] - b[2]];
        let pt = [
            b[0] + bc[0] * w - q[0],
            b[1] + bc[1] * w - q[1],
            b[2] + bc[2] * w - q[2],
        ];
        return (dot(pt, pt) as f32, [0.0, (1.0 - w) as f32, w as f32]);
    }
    let sum = va + vb + vc;
    if !sum.is_finite() || sum <= 1e-18 {
        // Degenerate/collinear triangle: fall back to closest vertex
        let da = dot(ap, ap);
        let db = dot(bp, bp);
        let dc = dot(cp_v, cp_v);
        return if da <= db && da <= dc {
            (da as f32, [1.0, 0.0, 0.0])
        } else if db <= dc {
            (db as f32, [0.0, 1.0, 0.0])
        } else {
            (dc as f32, [0.0, 0.0, 1.0])
        };
    }
    let denom = 1.0 / sum;
    let v = vb * denom;
    let w = vc * denom;
    let u = 1.0 - v - w;
    let pt = [
        a[0] * u + b[0] * v + c[0] * w - q[0],
        a[1] * u + b[1] * v + c[1] * w - q[1],
        a[2] * u + b[2] * v + c[2] * w - q[2],
    ];
    (dot(pt, pt) as f32, [u as f32, v as f32, w as f32])
}

fn tri_uv_center(uvs: &[[f32; 2]; 3]) -> [f32; 2] {
    [
        (uvs[0][0] + uvs[1][0] + uvs[2][0]) / 3.0,
        (uvs[0][1] + uvs[1][1] + uvs[2][1]) / 3.0,
    ]
}

#[inline]
fn point_aabb_dist_sq(p: [f32; 3], mn: [f32; 3], mx: [f32; 3]) -> f32 {
    let mut d2 = 0.0f32;
    for k in 0..3 {
        if p[k] < mn[k] {
            let d = mn[k] - p[k];
            d2 += d * d;
        } else if p[k] > mx[k] {
            let d = p[k] - mx[k];
            d2 += d * d;
        }
    }
    d2
}

fn pick_target_seed(pos: [f32; 3], norm: [f32; 3], mat_id: u16, lod0_tris: &[Lod0Tri]) -> usize {
    let mut best_d2 = f32::INFINITY;
    let mut best_ti = usize::MAX;

    for (ti, t) in lod0_tris.iter().enumerate() {
        if t.mat_id != mat_id {
            continue;
        }
        let dot_n = t.n[0] * norm[0] + t.n[1] * norm[1] + t.n[2] * norm[2];
        if dot_n <= 0.25 {
            continue;
        }
        if point_aabb_dist_sq(pos, t.bb_min, t.bb_max) >= best_d2 {
            continue;
        }
        let (d2, _) = closest_point_barycentric(pos, t.p);
        if d2 < best_d2 {
            best_d2 = d2;
            best_ti = ti;
        }
    }
    if best_ti != usize::MAX {
        return best_ti;
    }
    // Second fallback: stay within same material even if normal tilted
    for (ti, t) in lod0_tris.iter().enumerate() {
        if t.mat_id != mat_id {
            continue;
        }
        if point_aabb_dist_sq(pos, t.bb_min, t.bb_max) >= best_d2 {
            continue;
        }
        let (d2, _) = closest_point_barycentric(pos, t.p);
        if d2 < best_d2 {
            best_d2 = d2;
            best_ti = ti;
        }
    }
    if best_ti != usize::MAX {
        return best_ti;
    }
    for (ti, t) in lod0_tris.iter().enumerate() {
        if point_aabb_dist_sq(pos, t.bb_min, t.bb_max) >= best_d2 {
            continue;
        }
        let (d2, _) = closest_point_barycentric(pos, t.p);
        if d2 < best_d2 {
            best_d2 = d2;
            best_ti = ti;
        }
    }
    best_ti
}

fn project_corner_in_island(
    pos: [f32; 3],
    norm: [f32; 3],
    seed_ti: usize,
    lod0_tris: &[Lod0Tri],
    uv0_packed: bool,
) -> ([f32; 2], [f32; 3]) {
    if seed_ti >= lod0_tris.len() {
        return ([0.0, 0.0], norm);
    }
    let seed = &lod0_tris[seed_ti];
    let island = seed.island;
    let seed_uv0 = tri_uv_center(&seed.uv0);

    let mut best_d2 = f32::INFINITY;
    let mut best_bary = [1.0f32, 0.0, 0.0];
    let mut best_ti = usize::MAX;

    // Prefer triangles in the same island without a cyclic UV0 jump from seed
    // (skip UV0 jump guard for unbounded BoxProj UVs which routinely span > 1.0).
    for (ti, t) in lod0_tris.iter().enumerate() {
        if t.island != island {
            continue;
        }
        if point_aabb_dist_sq(pos, t.bb_min, t.bb_max) >= best_d2 {
            continue;
        }
        if uv0_packed {
            let c0 = tri_uv_center(&t.uv0);
            if (c0[0] - seed_uv0[0]).abs() > 0.35 || (c0[1] - seed_uv0[1]).abs() > 0.35 {
                continue;
            }
        }
        let (d2, bary) = closest_point_barycentric(pos, t.p);
        if d2 < best_d2 {
            best_d2 = d2;
            best_bary = bary;
            best_ti = ti;
        }
    }

    if best_ti == usize::MAX {
        for (ti, t) in lod0_tris.iter().enumerate() {
            if t.island != island {
                continue;
            }
            if point_aabb_dist_sq(pos, t.bb_min, t.bb_max) >= best_d2 {
                continue;
            }
            let (d2, bary) = closest_point_barycentric(pos, t.p);
            if d2 < best_d2 {
                best_d2 = d2;
                best_bary = bary;
                best_ti = ti;
            }
        }
    }

    if best_ti == usize::MAX {
        let (_, bary) = closest_point_barycentric(pos, seed.p);
        best_bary = bary;
        best_ti = seed_ti;
    }

    let t = &lod0_tris[best_ti];
    let uv0 = [
        canon_f32(
            t.uv0[0][0] * best_bary[0] + t.uv0[1][0] * best_bary[1] + t.uv0[2][0] * best_bary[2],
        ),
        canon_f32(
            t.uv0[0][1] * best_bary[0] + t.uv0[1][1] * best_bary[1] + t.uv0[2][1] * best_bary[2],
        ),
    ];
    let nx = t.cn[0][0] * best_bary[0] + t.cn[1][0] * best_bary[1] + t.cn[2][0] * best_bary[2];
    let ny = t.cn[0][1] * best_bary[0] + t.cn[1][1] * best_bary[1] + t.cn[2][1] * best_bary[2];
    let nz = t.cn[0][2] * best_bary[0] + t.cn[1][2] * best_bary[1] + t.cn[2][2] * best_bary[2];
    let nlen = (nx * nx + ny * ny + nz * nz).sqrt();
    let proj_n = if nlen > 1e-6 {
        let cand = [nx / nlen, ny / nlen, nz / nlen];
        if cand[0] * norm[0] + cand[1] * norm[1] + cand[2] * norm[2] > 0.1 {
            [canon_f32(cand[0]), canon_f32(cand[1]), canon_f32(cand[2])]
        } else {
            norm
        }
    } else {
        norm
    };
    (uv0, proj_n)
}

fn build_tri_soup_projected(
    mesh: &PolyMesh,
    normals: &[Vec<Vec3>],
    uv1_faces: Option<&[Vec<[f32; 2]>]>,
    vert_colors: Option<&[[u8; 4]]>,
    lod0_tris: &[Lod0Tri],
    scale: f64,
    uv0_packed: bool,
) -> Vec<TriCorner> {
    let mut corners = Vec::with_capacity(mesh.faces.len() * 6);
    for (fi, f) in mesh.faces.iter().enumerate() {
        let face_n = zup_to_yup_dir(mesh.face_normal(fi));
        let uv1_f = uv1_faces.and_then(|fs| fs.get(fi));
        for [c0, c1, c2] in triangulate_corners_safe(mesh, fi) {
            let p0 = zup_to_yup_pos(mesh.verts[f.verts[c0]], scale);
            let p1 = zup_to_yup_pos(mesh.verts[f.verts[c1]], scale);
            let p2 = zup_to_yup_pos(mesh.verts[f.verts[c2]], scale);
            let ab = [
                f64::from(p1[0] - p0[0]),
                f64::from(p1[1] - p0[1]),
                f64::from(p1[2] - p0[2]),
            ];
            let ac = [
                f64::from(p2[0] - p0[0]),
                f64::from(p2[1] - p0[1]),
                f64::from(p2[2] - p0[2]),
            ];
            let cx = ab[1] * ac[2] - ab[2] * ac[1];
            let cy = ab[2] * ac[0] - ab[0] * ac[2];
            let cz = ab[0] * ac[1] - ab[1] * ac[0];
            if cx * cx + cy * cy + cz * cz <= 1e-24 {
                continue;
            }
            let centroid = [
                (p0[0] + p1[0] + p2[0]) / 3.0,
                (p0[1] + p1[1] + p2[1]) / 3.0,
                (p0[2] + p1[2] + p2[2]) / 3.0,
            ];
            let seed_ti = pick_target_seed(centroid, face_n, f.mat_id, lod0_tris);

            for (ci, pos) in [(c0, p0), (c1, p1), (c2, p2)] {
                let vi = f.verts[ci];
                let n = normals
                    .get(fi)
                    .and_then(|ns| ns.get(ci))
                    .copied()
                    .unwrap_or_else(|| mesh.face_normal(fi));
                let fallback_n = zup_to_yup_dir(n);
                let (uv0, proj_n) =
                    project_corner_in_island(pos, fallback_n, seed_ti, lod0_tris, uv0_packed);
                let uv1 = uv1_f
                    .and_then(|us| us.get(ci))
                    .copied()
                    .unwrap_or([0.0, 0.0]);
                let color = vert_colors
                    .and_then(|cs| cs.get(vi))
                    .copied()
                    .unwrap_or([255, 255, 255, 255]);
                corners.push(TriCorner {
                    mat_id: f.mat_id,
                    pos,
                    norm: proj_n,
                    uv0,
                    uv1,
                    color,
                });
            }
        }
    }
    corners
}

fn make_dedup_key(
    c: &TriCorner,
    tan: [f32; 4],
    with_tangents: bool,
    with_uv1: bool,
    with_colors: bool,
) -> VertexDedupKey {
    VertexDedupKey {
        pos: c.pos.map(f32::to_bits),
        norm: quant_dir_key(c.norm),
        uv0: c.uv0.map(f32::to_bits),
        uv1: if with_uv1 {
            c.uv1.map(f32::to_bits)
        } else {
            [0, 0]
        },
        tan: if with_tangents {
            quant_dir_key([tan[0], tan[1], tan[2]])
        } else {
            [0, 0, 0]
        },
        tan_sign: if with_tangents && tan[3] < 0.0 { 0 } else { 1 },
        color: if with_colors { c.color } else { [0; 4] },
    }
}

fn weld_and_build_primitives(
    corners: &[TriCorner],
    with_tangents: bool,
    with_uv1: bool,
    with_colors: bool,
) -> Vec<CompiledPrimitive> {
    if corners.is_empty() {
        return Vec::new();
    }

    let tangents = if with_tangents {
        let inputs: Vec<TriCornerInput> = corners
            .iter()
            .map(|c| TriCornerInput {
                pos: c.pos,
                norm: c.norm,
                uv0: c.uv0,
            })
            .collect();
        Some(compute_tangents(&inputs))
    } else {
        None
    };

    // Bucket corner indices by mat_id using BTreeMap for deterministic sorting
    let mut buckets: BTreeMap<u16, Vec<usize>> = BTreeMap::new();
    for (ci, c) in corners.iter().enumerate() {
        buckets.entry(c.mat_id).or_default().push(ci);
    }

    let mut prims = Vec::with_capacity(buckets.len());
    for (mat_id, corner_ids) in buckets {
        let mut dedup: BTreeMap<VertexDedupKey, u32> = BTreeMap::new();
        let mut positions = Vec::new();
        let mut normals = Vec::new();
        let mut out_tangents = if with_tangents {
            Some(Vec::new())
        } else {
            None
        };
        let mut uv0 = Vec::new();
        let mut uv1 = if with_uv1 { Some(Vec::new()) } else { None };
        let mut colors = if with_colors { Some(Vec::new()) } else { None };
        let mut indices = Vec::with_capacity(corner_ids.len());

        for tri in corner_ids.chunks_exact(3) {
            let [c0, c1, c2] = [tri[0], tri[1], tri[2]];
            let t0 = tangents.as_ref().map_or([1.0, 0.0, 0.0, 1.0], |ts| ts[c0]);
            let t1 = tangents.as_ref().map_or([1.0, 0.0, 0.0, 1.0], |ts| ts[c1]);
            let t2 = tangents.as_ref().map_or([1.0, 0.0, 0.0, 1.0], |ts| ts[c2]);
            let k0 = make_dedup_key(&corners[c0], t0, with_tangents, with_uv1, with_colors);
            let k1 = make_dedup_key(&corners[c1], t1, with_tangents, with_uv1, with_colors);
            let k2 = make_dedup_key(&corners[c2], t2, with_tangents, with_uv1, with_colors);
            if k0 == k1 || k1 == k2 || k2 == k0 {
                continue;
            }
            for (ci, key, tan) in [(c0, k0, t0), (c1, k1, t1), (c2, k2, t2)] {
                let c = &corners[ci];
                let vidx = if let Some(&existing) = dedup.get(&key) {
                    existing
                } else {
                    let idx = positions.len() as u32;
                    dedup.insert(key, idx);
                    positions.push(c.pos);
                    normals.push(c.norm);
                    uv0.push(c.uv0);
                    if let Some(ref mut ts) = out_tangents {
                        ts.push(tan);
                    }
                    if let Some(ref mut u1s) = uv1 {
                        u1s.push(c.uv1);
                    }
                    if let Some(ref mut cs) = colors {
                        cs.push(c.color);
                    }
                    idx
                };
                indices.push(vidx);
            }
        }

        if indices.is_empty() {
            continue;
        }
        prims.push(CompiledPrimitive {
            mat_id,
            positions,
            normals,
            tangents: out_tangents,
            uv0,
            uv1,
            colors,
            indices,
        });
    }
    prims
}
