//! Opt-in Unreal Engine 5.4–5.6 static mesh compiler and preflight verifier.
//!
//! Compiles immutable `forma_core::PolyMesh` / `Scene` geometry into a deterministic
//! `CompiledAsset` intermediate representation (meters, Y-up RH) before emitting
//! GLB 2.0, OpenUSD ASCII (`.usda`), or running binary/schema preflight checks.

pub mod collision;
pub mod compile;
pub mod glb;
pub mod hygiene;
pub mod manifest;
pub mod mcp;
mod output;
pub mod tangent;
pub mod usda;
pub mod verify;

pub use output::{
    prepare_asset, publish_files, verify_file_path, verify_file_with_options, write_asset_to_path,
    AssetFile, AssetOutputs,
};
use serde::{Deserialize, Serialize};
use std::io::Write;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ExportProfile {
    Nanite,
    Classic,
    Mobile,
}

impl ExportProfile {
    pub fn parse(s: &str) -> Result<Self, String> {
        match s.to_lowercase().as_str() {
            "nanite" => Ok(Self::Nanite),
            "classic" => Ok(Self::Classic),
            "mobile" => Ok(Self::Mobile),
            _ => Err(format!("unknown profile '{s}' (use nanite|classic|mobile)")),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum PivotMode {
    Keep,
    Origin,
    BottomCenter,
    Corner,
}

impl PivotMode {
    pub fn parse(s: &str) -> Result<Self, String> {
        match s.to_lowercase().as_str() {
            "keep" => Ok(Self::Keep),
            "origin" => Ok(Self::Origin),
            "corner" => Ok(Self::Corner),
            "bottom-center" | "bottom_center" | "bottomcenter" => Ok(Self::BottomCenter),
            _ => Err(format!(
                "unknown pivot '{s}' (use origin|corner|bottom-center)"
            )),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum OutputFormat {
    Glb,
    Usda,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum UvMode {
    Auto,
    Lscm,
    BoxProj,
    Preserve,
}

impl UvMode {
    pub fn parse(s: &str) -> Result<Self, String> {
        match s.to_lowercase().as_str() {
            "auto" => Ok(Self::Auto),
            "lscm" => Ok(Self::Lscm),
            "box" | "boxproj" | "triplanar" => Ok(Self::BoxProj),
            "preserve" | "keep" => Ok(Self::Preserve),
            _ => Err(format!(
                "unknown uv-mode '{s}' (use auto|lscm|box|preserve)"
            )),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CollisionConfig {
    #[serde(default)]
    pub mode: CollisionMode,
    pub enabled: bool,
    pub prefer_ubx_threshold: f64,
    pub max_hull_verts: usize,
    pub concavity_warn: f64,
    pub decompose: bool,
    pub max_hulls: usize,
    pub decompose_concavity: f64,
    pub min_thickness_m: f64,
}

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum CollisionMode {
    #[default]
    Auto,
    Box,
    Hull,
    None,
    Decomp,
}

impl CollisionMode {
    pub fn parse(s: &str) -> Result<Self, String> {
        match s {
            "auto" => Ok(Self::Auto),
            "box" => Ok(Self::Box),
            "hull" => Ok(Self::Hull),
            "none" => Ok(Self::None),
            "decomp" => Ok(Self::Decomp),
            _ => Err(format!(
                "unknown collision mode '{s}' (use auto|box|hull|none|decomp)"
            )),
        }
    }
}

impl Default for CollisionConfig {
    fn default() -> Self {
        Self {
            mode: CollisionMode::Auto,
            enabled: true,
            prefer_ubx_threshold: 0.98,
            max_hull_verts: 16,
            concavity_warn: 0.25,
            decompose: false,
            max_hulls: 32,
            decompose_concavity: 0.15,
            min_thickness_m: 0.01,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct UeExportConfig {
    pub asset_name: String,
    pub prefix_sm: bool,
    #[serde(default)]
    pub name_prefix: Option<String>,
    pub profile: ExportProfile,
    pub pivot: PivotMode,
    pub merge_scene: bool,
    pub lightmap_res: Option<u32>,
    pub compute_tangents: bool,
    pub vertex_masks: bool,
    pub collision: CollisionConfig,
    pub lods: Vec<f32>,
    pub socket_tags: Vec<String>,
    pub uv_mode: UvMode,
    pub uv_units_per_meter: f32,
    pub uv0_angle_deg: f64,
    pub uv0_margin: f32,
    pub uv1_hard_angle_deg: f64,
}

impl UeExportConfig {
    pub fn for_profile(asset_name: impl Into<String>, profile: ExportProfile) -> Self {
        let (lightmap_res, lods) = match profile {
            ExportProfile::Nanite => (None, Vec::new()),
            ExportProfile::Classic => (Some(128), vec![1.0, 0.5, 0.25, 0.12]),
            ExportProfile::Mobile => (Some(64), vec![1.0, 0.40, 0.15]),
        };
        let mut collision = CollisionConfig::default();
        if profile == ExportProfile::Mobile {
            collision.max_hulls = 8;
        }
        Self {
            asset_name: asset_name.into(),
            prefix_sm: true,
            name_prefix: None,
            profile,
            pivot: PivotMode::BottomCenter,
            merge_scene: true,
            lightmap_res,
            compute_tangents: true,
            vertex_masks: false,
            collision,
            lods,
            socket_tags: Vec::new(),
            uv_mode: UvMode::Auto,
            uv_units_per_meter: 1.0,
            uv0_angle_deg: 45.0,
            uv0_margin: 0.02,
            uv1_hard_angle_deg: 66.0,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CompiledMaterial {
    pub name: String,
    pub color: [f32; 4],
    pub metallic: f32,
    pub roughness: f32,
    /// Linear RGB, before application of the emissive strength.
    #[serde(default)]
    pub emissive: [f32; 3],
    #[serde(default = "unit_emissive_strength")]
    pub emissive_strength: f32,
    #[serde(default)]
    pub transmission: f32,
    #[serde(default = "default_ior")]
    pub ior: f32,
    #[serde(default)]
    pub double_sided: bool,
}

fn unit_emissive_strength() -> f32 {
    1.0
}

fn default_ior() -> f32 {
    1.5
}

impl Default for CompiledMaterial {
    fn default() -> Self {
        Self {
            name: "M_default".into(),
            color: [1.0; 4],
            metallic: 0.0,
            roughness: 0.5,
            emissive: [0.0; 3],
            emissive_strength: unit_emissive_strength(),
            transmission: 0.0,
            ior: default_ior(),
            double_sided: false,
        }
    }
}

impl CompiledMaterial {
    fn is_finite(&self) -> bool {
        self.color
            .iter()
            .chain(&self.emissive)
            .chain([
                &self.metallic,
                &self.roughness,
                &self.emissive_strength,
                &self.transmission,
                &self.ior,
            ])
            .all(|value| value.is_finite())
    }
}

/// Format-agnostic, 100% deterministic intermediate representation (meters, Y-up RH).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CompiledAsset {
    pub name: String,
    pub materials: Vec<CompiledMaterial>,
    pub lods: Vec<CompiledLod>,
    pub colliders: Vec<CompiledCollider>,
    pub sockets: Vec<CompiledSocket>,
    pub diagnostics: Vec<Diagnostic>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CompiledLod {
    pub level: u8,
    pub primitives: Vec<CompiledPrimitive>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CompiledPrimitive {
    pub mat_id: u16,
    pub positions: Vec<[f32; 3]>,
    pub normals: Vec<[f32; 3]>,
    pub tangents: Option<Vec<[f32; 4]>>,
    pub uv0: Vec<[f32; 2]>,
    pub uv1: Option<Vec<[f32; 2]>>,
    pub colors: Option<Vec<[u8; 4]>>,
    pub indices: Vec<u32>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ColliderKind {
    BoxUbx,
    ConvexUcx,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CompiledCollider {
    pub name: String,
    pub kind: ColliderKind,
    pub positions: Vec<[f32; 3]>,
    pub indices: Vec<u32>,
    pub concavity: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CompiledSocket {
    pub name: String,
    pub translation: [f32; 3],
    pub rotation_xyzw: [f32; 4],
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum DiagLevel {
    Info,
    Warn,
    Error,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Diagnostic {
    pub level: DiagLevel,
    pub code: String,
    pub message: String,
}

pub trait AssetEmitter {
    fn emit(&self, asset: &CompiledAsset, out: &mut dyn Write) -> Result<(), String>;
}
