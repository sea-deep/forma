//! Pure-Rust MikkTSpace-compatible TANGENT (xyzw) generator.
//!
//! Groups triangle corners strictly by `(q_pos, q_norm, q_uv0, det_sign)` so lightmap
//! `UV1` seams never fracture smooth shading tangents, and mirrored UV islands never
//! cancel each other out.

use crate::hygiene::canon_f32;
use std::collections::BTreeMap;

#[derive(Debug, Clone, Copy)]
pub struct TriCornerInput {
    pub pos: [f32; 3],
    pub norm: [f32; 3],
    pub uv0: [f32; 2],
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct TangentGroupKey {
    pos: [i64; 3],
    norm: [i32; 3],
    uv0: [i64; 2],
    det_sign: u8,
}

#[inline]
fn quant_coord(v: f32) -> i64 {
    let c = canon_f32(v) as f64;
    (c * 1e5)
        .clamp(i64::MIN as f64 * 0.5, i64::MAX as f64 * 0.5)
        .round() as i64
}

/// Pole-free quantized unit direction key avoiding octahedral `-Z` seam splits.
#[inline]
pub fn quant_dir_key(n: [f32; 3]) -> [i32; 3] {
    let u = norm3([
        canon_f32(n[0]) as f64,
        canon_f32(n[1]) as f64,
        canon_f32(n[2]) as f64,
    ]);
    [
        (u[0] * 1e4).round() as i32,
        (u[1] * 1e4).round() as i32,
        (u[2] * 1e4).round() as i32,
    ]
}

#[inline]
pub fn oct_encode_snorm16(n: [f32; 3]) -> [i16; 2] {
    let sum = n[0].abs() + n[1].abs() + n[2].abs();
    let (mut x, mut y) = if sum > 1e-8 {
        (n[0] / sum, n[1] / sum)
    } else {
        (0.0, 0.0)
    };
    if n[2] < 0.0 {
        let ox = x;
        let oy = y;
        x = (1.0 - oy.abs()) * if ox >= 0.0 { 1.0 } else { -1.0 };
        y = (1.0 - ox.abs()) * if oy >= 0.0 { 1.0 } else { -1.0 };
    }
    [
        (x.clamp(-1.0, 1.0) * 32767.0).round() as i16,
        (y.clamp(-1.0, 1.0) * 32767.0).round() as i16,
    ]
}

#[inline]
fn sub3(a: [f32; 3], b: [f32; 3]) -> [f64; 3] {
    [
        (a[0] - b[0]) as f64,
        (a[1] - b[1]) as f64,
        (a[2] - b[2]) as f64,
    ]
}

#[inline]
fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
fn cross3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

#[inline]
fn norm3(a: [f64; 3]) -> [f64; 3] {
    let l = dot3(a, a).sqrt();
    if l > 1e-12 {
        [a[0] / l, a[1] / l, a[2] / l]
    } else {
        [0.0, 0.0, 0.0]
    }
}

/// Frisvad's branchless orthonormal tangent fallback when UV area is completely degenerate.
pub fn frisvad_tangent(n: [f64; 3]) -> [f64; 3] {
    if n[2] < -0.9999999 {
        [0.0, -1.0, 0.0]
    } else {
        let a = 1.0 / (1.0 + n[2]);
        let b = -n[0] * n[1] * a;
        norm3([1.0 - n[0] * n[0] * a, b, -n[0]])
    }
}

/// Compute one orthogonal unit tangent `[tx, ty, tz, w]` per triangle corner (`corners.len() % 3 == 0`).
pub fn compute_tangents(corners: &[TriCornerInput]) -> Vec<[f32; 4]> {
    let nc = corners.len();
    assert_eq!(nc % 3, 0, "corners must be triangles");
    let nt = nc / 3;
    let mut out = vec![[1.0f32, 0.0, 0.0, 1.0]; nc];
    if nt == 0 {
        return out;
    }

    #[derive(Clone, Copy)]
    struct TriFrame {
        t: [f64; 3],
        b: [f64; 3],
        det_sign: u8,
        valid: bool,
    }

    let mut tri_frames = Vec::with_capacity(nt);
    for ti in 0..nt {
        let c0 = corners[ti * 3];
        let c1 = corners[ti * 3 + 1];
        let c2 = corners[ti * 3 + 2];
        let dp1 = sub3(c1.pos, c0.pos);
        let dp2 = sub3(c2.pos, c0.pos);
        let du1 = (c1.uv0[0] - c0.uv0[0]) as f64;
        let dv1 = (c1.uv0[1] - c0.uv0[1]) as f64;
        let du2 = (c2.uv0[0] - c0.uv0[0]) as f64;
        let dv2 = (c2.uv0[1] - c0.uv0[1]) as f64;
        let det = du1 * dv2 - du2 * dv1;
        if det.abs() > 1e-20 {
            let ds = det.signum();
            let t_raw = [
                (dp1[0] * dv2 - dp2[0] * dv1) * ds,
                (dp1[1] * dv2 - dp2[1] * dv1) * ds,
                (dp1[2] * dv2 - dp2[2] * dv1) * ds,
            ];
            let b_raw = [
                (dp2[0] * du1 - dp1[0] * du2) * ds,
                (dp2[1] * du1 - dp1[1] * du2) * ds,
                (dp2[2] * du1 - dp1[2] * du2) * ds,
            ];
            let valid = dot3(t_raw, t_raw) > 1e-24 && dot3(b_raw, b_raw) > 1e-24;
            tri_frames.push(TriFrame {
                t: norm3(t_raw),
                b: norm3(b_raw),
                det_sign: if det < 0.0 { 0 } else { 1 },
                valid,
            });
        } else {
            tri_frames.push(TriFrame {
                t: [0.0; 3],
                b: [0.0; 3],
                det_sign: 1,
                valid: false,
            });
        }
    }

    // Group corners strictly in deterministic scan order
    type PosNormSignKey = ([i64; 3], [i32; 3], u8);
    type PosNormKey = ([i64; 3], [i32; 3]);
    type PosNormUvKey = ([i64; 3], [i32; 3], [i64; 2]);
    type TangentPair = ([f64; 3], [f64; 3]);
    let mut groups: BTreeMap<TangentGroupKey, ([f64; 3], [f64; 3], usize)> = BTreeMap::new();
    let mut fallback_by_pos_norm_sign: BTreeMap<PosNormSignKey, TangentPair> = BTreeMap::new();
    let mut fallback_by_pos_norm_any: BTreeMap<PosNormKey, TangentPair> = BTreeMap::new();
    let mut fallback_by_pos_norm_uv_any: BTreeMap<PosNormUvKey, TangentPair> = BTreeMap::new();
    let mut corner_keys = Vec::with_capacity(nc);

    for ci in 0..nc {
        let ti = ci / 3;
        let li = ci % 3;
        let c = corners[ci];
        let tf = tri_frames[ti];
        let qpos = [
            quant_coord(c.pos[0]),
            quant_coord(c.pos[1]),
            quant_coord(c.pos[2]),
        ];
        let qnorm = quant_dir_key(c.norm);
        let quv0 = [quant_coord(c.uv0[0]), quant_coord(c.uv0[1])];
        let key = TangentGroupKey {
            pos: qpos,
            norm: qnorm,
            uv0: quv0,
            det_sign: tf.det_sign,
        };
        corner_keys.push(key);

        if tf.valid {
            let ca = corners[ti * 3 + li].pos;
            let cb = corners[ti * 3 + (li + 1) % 3].pos;
            let cc = corners[ti * 3 + (li + 2) % 3].pos;
            let e1 = norm3(sub3(cb, ca));
            let e2 = norm3(sub3(cc, ca));
            let angle = dot3(e1, e2).clamp(-1.0, 1.0).acos().max(1e-6);

            let n = norm3([c.norm[0] as f64, c.norm[1] as f64, c.norm[2] as f64]);
            let t_proj = norm3([
                tf.t[0] - n[0] * dot3(n, tf.t),
                tf.t[1] - n[1] * dot3(n, tf.t),
                tf.t[2] - n[2] * dot3(n, tf.t),
            ]);
            let b_proj = norm3([
                tf.b[0] - n[0] * dot3(n, tf.b),
                tf.b[1] - n[1] * dot3(n, tf.b),
                tf.b[2] - n[2] * dot3(n, tf.b),
            ]);
            if dot3(t_proj, t_proj) > 0.5 {
                let entry = groups.entry(key).or_insert(([0.0; 3], [0.0; 3], 0));
                entry.0[0] += t_proj[0] * angle;
                entry.0[1] += t_proj[1] * angle;
                entry.0[2] += t_proj[2] * angle;
                entry.1[0] += b_proj[0] * angle;
                entry.1[1] += b_proj[1] * angle;
                entry.1[2] += b_proj[2] * angle;
                entry.2 += 1;
                fallback_by_pos_norm_sign
                    .entry((qpos, qnorm, tf.det_sign))
                    .or_insert((t_proj, b_proj));
                fallback_by_pos_norm_any
                    .entry((qpos, qnorm))
                    .or_insert((t_proj, b_proj));
                fallback_by_pos_norm_uv_any
                    .entry((qpos, qnorm, quv0))
                    .or_insert((t_proj, b_proj));
            }
        }
    }

    for ci in 0..nc {
        let ti = ci / 3;
        let c = corners[ci];
        let tf = tri_frames[ti];
        let n = norm3([c.norm[0] as f64, c.norm[1] as f64, c.norm[2] as f64]);
        let key = corner_keys[ci];

        let (t_sum, b_sum) = if tf.valid {
            if let Some(&(ts, bs, cnt)) = groups.get(&key) {
                if cnt > 0 && dot3(ts, ts) > 1e-12 {
                    (ts, bs)
                } else if let Some(&(ft, fb)) =
                    fallback_by_pos_norm_sign.get(&(key.pos, key.norm, key.det_sign))
                {
                    (ft, fb)
                } else {
                    let ft = frisvad_tangent(n);
                    (ft, cross3(n, ft))
                }
            } else if let Some(&(ft, fb)) =
                fallback_by_pos_norm_sign.get(&(key.pos, key.norm, key.det_sign))
            {
                (ft, fb)
            } else {
                let ft = frisvad_tangent(n);
                (ft, cross3(n, ft))
            }
        } else if let Some(&(ft, fb)) =
            fallback_by_pos_norm_uv_any.get(&(key.pos, key.norm, key.uv0))
        {
            (ft, fb)
        } else if let Some(&(ft, fb)) = fallback_by_pos_norm_any.get(&(key.pos, key.norm)) {
            (ft, fb)
        } else if let Some((ft, fb)) = (0..3).find_map(|sib| {
            let sk = corner_keys[ti * 3 + sib];
            fallback_by_pos_norm_any.get(&(sk.pos, sk.norm)).copied()
        }) {
            (ft, fb)
        } else {
            let ft = frisvad_tangent(n);
            (ft, cross3(n, ft))
        };

        let mut t = norm3([
            t_sum[0] - n[0] * dot3(n, t_sum),
            t_sum[1] - n[1] * dot3(n, t_sum),
            t_sum[2] - n[2] * dot3(n, t_sum),
        ]);
        if dot3(t, t) < 0.5 {
            t = frisvad_tangent(n);
        }
        let w = if dot3(cross3(n, t), b_sum) < 0.0 {
            -1.0f32
        } else {
            1.0f32
        };
        out[ci] = [
            canon_f32(t[0] as f32),
            canon_f32(t[1] as f32),
            canon_f32(t[2] as f32),
            w,
        ];
    }
    out
}
