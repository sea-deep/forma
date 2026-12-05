//! Standalone stdio MCP adapter for the Unreal asset pipeline.

use crate::compile::compile_scene;
use crate::manifest::{interchange_settings, KitManifest, ManifestAsset};
use crate::verify::VerifyOptions;
use crate::{
    prepare_asset, publish_files, verify_file_with_options, AssetFile, CollisionMode,
    ExportProfile, PivotMode, UeExportConfig,
};
use forma_core::Scene;
use forma_lang::{eval_script, Dialect};
use serde::Deserialize;
use serde_json::{json, Value};
use std::io::{self, BufRead, Write};
use std::path::{Path, PathBuf};

fn tool_defs() -> Value {
    json!([
        {
            "name": "ue_export",
            "description": "Compile Forma code or a file to GLB/USD and optional kit manifest.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "code": {"type": "string"},
                    "file": {"type": "string"},
                    "out": {"type": "string"},
                    "usd": {"type": "string"},
                    "manifest": {"type": "string"},
                    "profile": {"type": "string", "enum": ["classic", "nanite", "mobile"]},
                    "options": {"type": "object", "properties": {
                        "name": {"type": "string"},
                        "pivot": {"type": "string", "enum": ["bottom-center", "corner", "origin"]},
                        "collision": {"type": "string", "enum": ["auto", "box", "hull", "none", "decomp"]},
                        "last_part": {"type": "boolean"},
                        "vertex_masks": {"type": "boolean"},
                        "sockets": {"type": "array", "items": {"type": "string"}},
                        "split_lods": {"type": "boolean"}
                    }}
                }
            }
        },
        {
            "name": "ue_verify",
            "description": "Run offline UE mesh preflight.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "profile": {"type": "string", "enum": ["classic", "nanite", "mobile"]},
                    "strict": {"type": "boolean"},
                    "no_collision": {"type": "boolean"}
                },
                "required": ["path"]
            }
        },
        {
            "name": "ue_profiles",
            "description": "List export presets, options and Unreal import settings.",
            "inputSchema": {"type": "object", "properties": {}}
        }
    ])
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ExportArgs {
    code: Option<String>,
    file: Option<PathBuf>,
    out: Option<PathBuf>,
    usd: Option<PathBuf>,
    manifest: Option<PathBuf>,
    profile: Option<ExportProfile>,
    #[serde(default)]
    options: ExportOptions,
}

#[derive(Default, Deserialize)]
#[serde(default, deny_unknown_fields)]
struct ExportOptions {
    name: Option<String>,
    pivot: Option<PivotMode>,
    collision: Option<CollisionMode>,
    last_part: bool,
    vertex_masks: bool,
    sockets: Vec<String>,
    split_lods: bool,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct VerifyArgs {
    path: PathBuf,
    profile: Option<ExportProfile>,
    #[serde(default)]
    strict: bool,
    #[serde(default)]
    no_collision: bool,
}

fn export(args: ExportArgs) -> Result<Value, String> {
    let source = match (args.code, args.file.as_deref()) {
        (Some(code), None) => code,
        (None, Some(file)) => {
            std::fs::read_to_string(file).map_err(|e| format!("read {}: {e}", file.display()))?
        }
        _ => return Err("provide exactly one of code or file".into()),
    };
    if let Some(path) = &args.usd {
        if !path
            .extension()
            .and_then(|ext| ext.to_str())
            .is_some_and(|ext| ext.eq_ignore_ascii_case("usda") || ext.eq_ignore_ascii_case("usd"))
        {
            return Err("usd requires an ASCII .usda or .usd path".into());
        }
    }
    let paths: Vec<_> = args.out.iter().chain(&args.usd).collect();
    let primary = paths.first().ok_or("provide out or usd")?;
    let is_glb = primary
        .extension()
        .and_then(|ext| ext.to_str())
        .is_some_and(|ext| ext.eq_ignore_ascii_case("glb"));
    if args.options.split_lods && !is_glb {
        return Err("split_lods requires GLB output".into());
    }
    let manifest_path = args.manifest.or_else(|| {
        args.options
            .split_lods
            .then(|| primary.with_extension("kit.json"))
    });
    let profile = args.profile.unwrap_or(ExportProfile::Classic);
    let name = args.options.name.unwrap_or_else(|| {
        primary
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("FormaAsset")
            .to_owned()
    });
    let mut cfg = UeExportConfig::for_profile(name, profile);
    cfg.uv_mode = crate::UvMode::BoxProj;
    if let Some(pivot) = args.options.pivot {
        cfg.pivot = pivot;
    }
    cfg.merge_scene = !args.options.last_part;
    cfg.vertex_masks = args.options.vertex_masks;
    cfg.socket_tags = args.options.sockets;
    cfg.collision.mode = args.options.collision.unwrap_or_default();
    let options = VerifyOptions {
        profile: Some(profile),
        require_collision: cfg.collision.mode != CollisionMode::None,
        max_hulls: cfg.collision.max_hulls,
        max_hull_verts: cfg.collision.max_hull_verts,
        ..VerifyOptions::for_profile(profile)
    };
    let mut scene = Scene::new();
    scene.strict_manifold = true;
    eval_script(&mut scene, Dialect::Pipe, &source)?;
    let asset = compile_scene(&scene, &cfg)?;
    let mut files = Vec::new();
    let mut reports = Vec::new();
    for path in paths {
        let output = prepare_asset(&asset, path, args.options.split_lods, &options)?;
        reports.push(output.report);
        files.extend(output.files);
    }
    if let Some(path) = manifest_path {
        let base = path.parent().unwrap_or(Path::new("."));
        let mut manifest = KitManifest::new(profile, None, options.require_collision);
        manifest.recommended_interchange.import_sockets = !asset.sockets.is_empty();
        let part = scene
            .last_part_name()
            .filter(|_| !cfg.merge_scene || scene.part_names().len() == 1)
            .unwrap_or(&asset.name)
            .to_owned();
        manifest
            .parts
            .push(ManifestAsset::new(part, &asset, cfg.pivot, &files, base)?);
        files.push(AssetFile {
            path,
            bytes: serde_json::to_vec_pretty(&manifest).map_err(|e| e.to_string())?,
            lod: None,
        });
    }
    publish_files(&files, args.file.as_deref())?;
    Ok(json!({
        "asset": asset.name,
        "files": files.iter().map(|file| &file.path).collect::<Vec<_>>(),
        "diagnostics": asset.diagnostics,
        "verify": reports,
    }))
}

fn verify(args: VerifyArgs) -> Result<Value, String> {
    let options = VerifyOptions {
        profile: args.profile,
        strict: args.strict,
        require_collision: args.profile.is_some() && !args.no_collision,
        ..args
            .profile
            .map(VerifyOptions::for_profile)
            .unwrap_or_default()
    };
    let report = verify_file_with_options(&args.path, &options)?;
    serde_json::to_value(report).map_err(|e| e.to_string())
}

fn profiles() -> Value {
    let profiles: Vec<_> = [
        ExportProfile::Classic,
        ExportProfile::Nanite,
        ExportProfile::Mobile,
    ]
    .into_iter()
    .map(|profile| {
        let cfg = UeExportConfig::for_profile("", profile);
        json!({
            "profile": profile,
            "lods": cfg.lods,
            "lightmap_res": cfg.lightmap_res,
            "max_hulls": cfg.collision.max_hulls,
            "max_hull_verts": cfg.collision.max_hull_verts,
            "interchange": interchange_settings(profile, true),
        })
    })
    .collect();
    json!({
        "default": "classic",
        "profiles": profiles,
        "export": {
            "source": "Provide one of code or file.",
            "output": "Provide out, usd, or both.",
            "options": {
                "name": "string",
                "pivot": ["bottom-center", "corner", "origin"],
                "collision": ["auto", "box", "hull", "none", "decomp"],
                "last_part": "boolean",
                "vertex_masks": "boolean",
                "sockets": "array of semantic face tags",
                "split_lods": "boolean"
            }
        }
    })
}

fn call_tool(params: &Value) -> Result<Value, String> {
    let name = params["name"].as_str().ok_or("tool name is required")?;
    let args = params
        .get("arguments")
        .cloned()
        .unwrap_or_else(|| json!({}));
    match name {
        "ue_export" => export(serde_json::from_value(args).map_err(|e| e.to_string())?),
        "ue_verify" => verify(serde_json::from_value(args).map_err(|e| e.to_string())?),
        "ue_profiles" if args.as_object().is_some_and(serde_json::Map::is_empty) => Ok(profiles()),
        "ue_profiles" => Err("ue_profiles takes no arguments".into()),
        _ => Err(format!("unknown tool '{name}'")),
    }
}

fn error_response(id: Value, code: i32, message: &str) -> Value {
    json!({"jsonrpc": "2.0", "id": id, "error": {"code": code, "message": message}})
}

fn handle_line(line: &str) -> Option<Value> {
    let req: Value = match serde_json::from_str(line) {
        Ok(req) => req,
        Err(error) => return Some(error_response(Value::Null, -32700, &error.to_string())),
    };
    let id = req["id"].clone();
    let method = req["method"].as_str();
    if req["jsonrpc"] != "2.0"
        || method.is_none()
        || !(id.is_null() || id.is_string() || id.is_number())
    {
        return Some(error_response(
            Value::Null,
            -32600,
            "invalid JSON-RPC request",
        ));
    }
    req.get("id")?;
    let result = match method? {
        "initialize" => json!({
            "protocolVersion": "2024-11-05",
            "capabilities": {"tools": {}},
            "serverInfo": {"name": "forma-ue", "version": env!("CARGO_PKG_VERSION")}
        }),
        "ping" => json!({}),
        "tools/list" => json!({"tools": tool_defs()}),
        "tools/call" => match call_tool(&req["params"]) {
            Ok(value) => {
                let failed_preflight = value.get("ok").and_then(Value::as_bool) == Some(false);
                json!({"isError": failed_preflight, "content": [{"type": "text", "text": value.to_string()}]})
            }
            Err(error) => json!({"isError": true, "content": [{"type": "text", "text": error}]}),
        },
        _ => return Some(error_response(id, -32601, "unknown method")),
    };
    Some(json!({"jsonrpc": "2.0", "id": id, "result": result}))
}

pub fn run_mcp_stdio() -> Result<(), String> {
    let mut out = io::stdout().lock();
    for line in io::stdin().lock().lines() {
        let line = line.map_err(|error| error.to_string())?;
        if line.trim().is_empty() {
            continue;
        }
        if let Some(response) = handle_line(&line) {
            writeln!(out, "{response}")
                .and_then(|()| out.flush())
                .map_err(|error| error.to_string())?;
        }
    }
    Ok(())
}
