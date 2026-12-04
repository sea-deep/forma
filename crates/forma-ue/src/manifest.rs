// Manifest space is Z-up centimetres, matching the authored USD files.
use crate::{AssetFile, CompiledAsset, Diagnostic, ExportProfile, PivotMode};
use serde::Serialize;
use std::path::Path;
use std::path::PathBuf;

pub fn sha256_hex(data: &[u8]) -> String {
    const K: [u32; 64] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4,
        0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe,
        0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f,
        0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7,
        0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc,
        0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b,
        0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116,
        0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7,
        0xc67178f2,
    ];
    let mut h: [u32; 8] = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
        0x5be0cd19,
    ];
    let bit_len = (data.len() as u64) * 8;
    let mut msg = data.to_vec();
    msg.push(0x80);
    while (msg.len() % 64) != 56 {
        msg.push(0);
    }
    msg.extend_from_slice(&bit_len.to_be_bytes());
    for chunk in msg.chunks_exact(64) {
        let mut w = [0u32; 64];
        for i in 0..16 {
            w[i] = u32::from_be_bytes([
                chunk[4 * i],
                chunk[4 * i + 1],
                chunk[4 * i + 2],
                chunk[4 * i + 3],
            ]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = h;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let t1 = hh
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let t2 = s0.wrapping_add(maj);
            hh = g;
            g = f;
            f = e;
            e = d.wrapping_add(t1);
            d = c;
            c = b;
            b = a;
            a = t1.wrapping_add(t2);
        }
        for (slot, val) in h.iter_mut().zip([a, b, c, d, e, f, g, hh]) {
            *slot = slot.wrapping_add(val);
        }
    }
    let mut s = String::with_capacity(64);
    for word in h {
        s.push_str(&format!("{word:08x}"));
    }
    s
}

#[cfg(test)]
mod tests {
    use super::sha256_hex;

    #[test]
    fn sha256_matches_nist_vectors() {
        assert_eq!(
            sha256_hex(b""),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
        assert_eq!(
            sha256_hex(b"abc"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
    }
}

#[derive(Serialize)]
pub struct KitManifest {
    pub schema: &'static str,
    pub profile: ExportProfile,
    pub units: &'static str,
    pub grid_cm: Option<f32>,
    pub recommended_interchange: InterchangeSettings,
    pub parts: Vec<ManifestAsset>,
}

#[derive(Serialize)]
pub struct InterchangeSettings {
    pub collision: bool,
    pub import_collision_according_to_mesh_name: bool,
    pub generate_lightmap_uvs: bool,
    pub src_lightmap_index: u8,
    pub dst_lightmap_index: u8,
    pub interpret_lods: bool,
    pub import_sockets: bool,
    pub build_nanite: bool,
}

pub fn interchange_settings(profile: ExportProfile, collision: bool) -> InterchangeSettings {
    InterchangeSettings {
        collision,
        import_collision_according_to_mesh_name: collision,
        generate_lightmap_uvs: false,
        src_lightmap_index: 0,
        dst_lightmap_index: 1,
        interpret_lods: profile != ExportProfile::Nanite,
        import_sockets: false,
        build_nanite: profile == ExportProfile::Nanite,
    }
}

impl KitManifest {
    pub fn new(profile: ExportProfile, grid_cm: Option<f32>, collision: bool) -> Self {
        Self {
            schema: "forma-ue.kit.v1",
            profile,
            units: "cm",
            grid_cm,
            recommended_interchange: interchange_settings(profile, collision),
            parts: Vec::new(),
        }
    }
}

#[derive(Serialize)]
pub struct ManifestAsset {
    pub part: String,
    pub asset: String,
    pub file: PathBuf,
    pub sha256: String,
    pub pivot: PivotMode,
    pub bounds_cm: Bounds,
    pub lods: Vec<ManifestLod>,
    pub files: Vec<ManifestFile>,
    pub materials: Vec<String>,
    pub colliders: usize,
    pub sockets: Vec<ManifestSocket>,
    pub diagnostics: Vec<Diagnostic>,
    pub verify_ok: bool,
}

#[derive(Serialize)]
pub struct ManifestSocket {
    pub name: String,
    pub translation_cm: [f64; 3],
    pub rotation_xyzw: [f32; 4],
}

#[derive(Serialize)]
pub struct Bounds {
    pub min: [f64; 3],
    pub max: [f64; 3],
    pub size: [f64; 3],
}

#[derive(Serialize)]
pub struct ManifestLod {
    pub level: u8,
    pub triangles: usize,
}

#[derive(Serialize)]
pub struct ManifestFile {
    pub path: PathBuf,
    pub lod: Option<u8>,
    pub sha256: String,
}

impl ManifestAsset {
    pub fn new(
        part: String,
        asset: &CompiledAsset,
        pivot: PivotMode,
        source: &[AssetFile],
        base: &Path,
    ) -> Result<Self, String> {
        let mut min = [f64::INFINITY; 3];
        let mut max = [f64::NEG_INFINITY; 3];
        let lod0 = asset.lods.first().ok_or("asset has no render LOD")?;
        for &[x, y, z] in lod0.primitives.iter().flat_map(|p| &p.positions) {
            for (axis, coordinate) in [x, -z, y].into_iter().enumerate() {
                let cm = f64::from(coordinate) * 100.0;
                min[axis] = min[axis].min(cm);
                max[axis] = max[axis].max(cm);
            }
        }
        let files: Vec<_> = source
            .iter()
            .map(|file| {
                Ok(ManifestFile {
                    path: relative_path(base, &file.path)?,
                    lod: file.lod,
                    sha256: sha256_hex(&file.bytes),
                })
            })
            .collect::<Result<_, String>>()?;
        let primary = files.first().ok_or("missing primary output")?;
        let lods = asset
            .lods
            .iter()
            .map(|lod| ManifestLod {
                level: lod.level,
                triangles: lod.primitives.iter().map(|p| p.indices.len() / 3).sum(),
            })
            .collect();
        Ok(Self {
            part,
            asset: asset.name.clone(),
            file: primary.path.clone(),
            sha256: primary.sha256.clone(),
            pivot,
            bounds_cm: Bounds {
                min,
                max,
                size: std::array::from_fn(|i| max[i] - min[i]),
            },
            lods,
            files,
            materials: asset.materials.iter().map(|m| m.name.clone()).collect(),
            colliders: asset.colliders.len(),
            sockets: asset
                .sockets
                .iter()
                .map(|socket| {
                    let [x, y, z] = socket.translation;
                    let [qx, qy, qz, qw] = socket.rotation_xyzw;
                    ManifestSocket {
                        name: socket.name.clone(),
                        translation_cm: [x, -z, y].map(|value| f64::from(value) * 100.0),
                        rotation_xyzw: [qx, -qz, qy, qw],
                    }
                })
                .collect(),
            diagnostics: asset.diagnostics.clone(),
            verify_ok: true,
        })
    }
}

fn relative_path(base: &Path, path: &Path) -> Result<PathBuf, String> {
    let cwd = std::env::current_dir().map_err(|e| e.to_string())?;
    let absolute = |p: &Path| {
        let mut clean = PathBuf::new();
        for component in cwd.join(p).components() {
            match component {
                std::path::Component::ParentDir => {
                    clean.pop();
                }
                std::path::Component::CurDir => {}
                component => clean.push(component),
            }
        }
        clean
    };
    let base = absolute(base);
    let path = absolute(path);
    let common = base
        .components()
        .zip(path.components())
        .take_while(|(a, b)| a == b)
        .count();
    if common == 0 {
        return Ok(path);
    }
    let mut relative = PathBuf::new();
    for _ in base.components().skip(common) {
        relative.push("..");
    }
    relative.extend(path.components().skip(common));
    Ok(relative)
}
