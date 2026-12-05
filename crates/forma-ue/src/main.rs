use forma_core::Scene;
use forma_lang::{eval_script, Dialect};
use forma_ue::compile::{compile_mesh, compile_scene};
use forma_ue::manifest::{KitManifest, ManifestAsset};
use forma_ue::mcp::run_mcp_stdio;
use forma_ue::verify::VerifyOptions;
use forma_ue::{
    prepare_asset, publish_files, verify_file_with_options, AssetFile, CollisionMode,
    CompiledAsset, ExportProfile, PivotMode, UeExportConfig, UvMode,
};
use std::collections::BTreeSet;
use std::io::Read;
use std::path::{Path, PathBuf};

fn print_help() {
    println!(
        "forma-ue {} — Unreal Engine 5.4–5.6 static mesh compiler

Usage:
  forma-ue export [script.forma] --out <file.glb|file.usda> [options]
  forma-ue export [script.forma] --split-parts --out-dir <dir> [options]
  forma-ue verify <file.glb|file.usda> [options]
  forma-ue --mcp

Export options:
  --usd <file.usda>                  Write an additional USDA, or export only USDA
  --split-lods                       Write individual GLBs and a kit manifest
  --split-parts --format glb|usda   Export each part as its own asset (default glb)
  --manifest <file.json>             Write a forma-ue.kit.v1 sidecar
  --profile classic|nanite|mobile   Default classic
  --pivot bottom-center|corner|origin
  --prefix <identifier>              Mesh prefix, default SM_
  --name <name>                      Override the single asset name
  --last-part                        Export only the final assigned part
  --uv0 box|lscm|preserve           Default box
  --uv-period-cm <positive number>  Box projection repeat, default 100 cm
  --lightmap-res 64|128|256|512      Enable or set the lightmap resolution
  --lightmap-uv1                     Enable the standard lightmap resolution
  --lods <ratios>                    Comma-separated ratios in (0, 1]
  --collision auto|box|hull|none|decomp
  --max-hulls <count>                Default 32, or 8 for mobile
  --max-hull-verts <count>           Default 16
  --sockets <tags>                   Comma-separated semantic face tags
  --vertex-masks                     Include linear RGBA vertex masks

Export and verify options:
  --strict                           Treat studio policy warnings as errors
  --grid-cm 10|50|100                 Check horizontal grid alignment
  --max-materials <count>            Set the material slot warning threshold
  --json                             Report results as JSON

Verify also accepts --profile, --no-collision, --max-hulls and --max-hull-verts.
Export reads stdin when a script path is omitted or is '-'.",
        env!("CARGO_PKG_VERSION")
    );
}

struct ExportArgs {
    cfg: UeExportConfig,
    verify: VerifyOptions,
    script: Option<PathBuf>,
    out: Option<PathBuf>,
    usd: Option<PathBuf>,
    manifest: Option<PathBuf>,
    out_dir: Option<PathBuf>,
    name: Option<String>,
    format: String,
    split_lods: bool,
    split_parts: bool,
    json: bool,
}

fn positive<T: std::str::FromStr + PartialOrd + Default>(
    text: &str,
    flag: &str,
) -> Result<T, String> {
    let number: T = text
        .parse()
        .map_err(|_| format!("{flag} requires a positive number"))?;
    if number.partial_cmp(&T::default()) != Some(std::cmp::Ordering::Greater) {
        return Err(format!("{flag} requires a positive number"));
    }
    Ok(number)
}

fn grid(text: &str) -> Result<f32, String> {
    match text {
        "10" => Ok(10.0),
        "50" => Ok(50.0),
        "100" => Ok(100.0),
        _ => Err("--grid-cm requires 10, 50, or 100".into()),
    }
}

fn set_path(slot: &mut Option<PathBuf>, value: &str, option: &str) -> Result<(), String> {
    if slot.is_some() {
        return Err(format!("{option} specified more than once"));
    }
    *slot = Some(PathBuf::from(value));
    Ok(())
}

fn validate_prefix(prefix: &str) -> Result<(), String> {
    if !prefix.starts_with(|c: char| c.is_ascii_alphabetic() || c == '_')
        || !prefix
            .bytes()
            .all(|c| c.is_ascii_alphanumeric() || c == b'_')
    {
        return Err("--prefix must be an ASCII identifier".into());
    }
    Ok(())
}

fn parse_export_args(args: &[String]) -> Result<ExportArgs, String> {
    let profile = args
        .windows(2)
        .rfind(|pair| pair[0] == "--profile")
        .map(|pair| ExportProfile::parse(&pair[1]))
        .transpose()?
        .unwrap_or(ExportProfile::Classic);
    let mut ea = ExportArgs {
        cfg: UeExportConfig::for_profile("", profile),
        verify: VerifyOptions::for_profile(profile),
        script: None,
        out: None,
        usd: None,
        manifest: None,
        out_dir: None,
        name: None,
        format: "glb".into(),
        split_lods: false,
        split_parts: false,
        json: false,
    };
    ea.cfg.uv_mode = UvMode::BoxProj;
    let mut args = args.iter().map(String::as_str);
    while let Some(flag) = args.next() {
        let mut value = || {
            args.next()
                .ok_or_else(|| format!("{flag} requires a value"))
        };
        match flag {
            "--out" | "-o" => set_path(&mut ea.out, value()?, "--out")?,
            "--usd" => set_path(&mut ea.usd, value()?, "--usd")?,
            "--manifest" => set_path(&mut ea.manifest, value()?, "--manifest")?,
            "--out-dir" => set_path(&mut ea.out_dir, value()?, "--out-dir")?,
            "--format" => {
                ea.format = value()?.to_ascii_lowercase();
                if !matches!(ea.format.as_str(), "glb" | "usda") {
                    return Err("--format requires glb or usda".into());
                }
            }
            "--split-parts" => ea.split_parts = true,
            "--name" => ea.name = Some(value()?.to_owned()),
            "--prefix" => {
                let prefix = value()?;
                validate_prefix(prefix)?;
                ea.cfg.name_prefix = Some(prefix.to_owned());
            }
            "--no-sm" => ea.cfg.prefix_sm = false,
            "--profile" => {
                ExportProfile::parse(value()?)?;
            }
            "--pivot" => ea.cfg.pivot = PivotMode::parse(value()?)?,
            "--uv0" | "--uv-mode" => ea.cfg.uv_mode = UvMode::parse(value()?)?,
            "--uv-period-cm" | "--uv-units-per-meter" => {
                let operand = positive::<f32>(value()?, flag)?;
                let density = if flag == "--uv-period-cm" {
                    100.0 / operand
                } else {
                    operand
                };
                if !density.is_finite() || density <= 0.0 {
                    return Err(format!("{flag} produces a non-finite or zero UV density"));
                }
                ea.cfg.uv_units_per_meter = density;
            }
            "--lightmap-res" => {
                let res = value()?
                    .parse::<u32>()
                    .map_err(|_| "invalid --lightmap-res")?;
                if !matches!(res, 64 | 128 | 256 | 512) {
                    return Err("--lightmap-res requires 64, 128, 256, or 512".into());
                }
                ea.cfg.lightmap_res = Some(res);
            }
            "--lightmap-uv1" => {
                ea.cfg.lightmap_res.get_or_insert(128);
            }
            "--lods" => {
                ea.cfg.lods = value()?
                    .split(',')
                    .map(|ratio| {
                        let r = positive::<f32>(ratio.trim(), "--lods")?;
                        if r > 1.0 {
                            return Err("--lods ratios must be in (0, 1]".into());
                        }
                        Ok(r)
                    })
                    .collect::<Result<_, String>>()?;
            }
            "--split-lods" | "--lod-split" => ea.split_lods = true,
            "--scene" => ea.cfg.merge_scene = true,
            "--last-part" => ea.cfg.merge_scene = false,
            "--sockets" => {
                ea.cfg.socket_tags = value()?
                    .split(',')
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .map(str::to_owned)
                    .collect();
            }
            "--collision" => ea.cfg.collision.mode = CollisionMode::parse(value()?)?,
            "--decompose" => ea.cfg.collision.mode = CollisionMode::Decomp,
            "--no-collision" => ea.cfg.collision.mode = CollisionMode::None,
            "--max-hulls" => ea.cfg.collision.max_hulls = positive(value()?, flag)?,
            "--max-hull-verts" => {
                let limit = positive(value()?, flag)?;
                if limit < 4 {
                    return Err("--max-hull-verts requires at least 4".into());
                }
                ea.cfg.collision.max_hull_verts = limit;
            }
            "--vertex-masks" => ea.cfg.vertex_masks = true,
            "--grid-cm" => ea.verify.grid_cm = Some(grid(value()?)?),
            "--max-materials" => ea.verify.max_materials = positive(value()?, flag)?,
            "--strict" => ea.verify.strict = true,
            "--json" => ea.json = true,
            "-" => set_path(&mut ea.script, "-", "script")?,
            flag if flag.starts_with('-') => return Err(format!("unknown flag '{flag}'")),
            filename => set_path(&mut ea.script, filename, "script")?,
        }
    }
    ea.verify.require_collision = ea.cfg.collision.mode != CollisionMode::None;
    ea.verify.max_hulls = ea.cfg.collision.max_hulls;
    ea.verify.max_hull_verts = ea.cfg.collision.max_hull_verts;
    ea.script = ea.script.filter(|p| p != Path::new("-"));
    if ea.split_parts {
        if ea.out_dir.is_none()
            || ea.out.is_some()
            || ea.usd.is_some()
            || ea.name.is_some()
            || !ea.cfg.merge_scene
        {
            return Err("--split-parts requires --out-dir and per-part names".into());
        }
    } else if ea.out.is_none() && ea.usd.is_none() {
        return Err("missing required --out <file.glb|file.usda> or --usd <file.usda>".into());
    } else if ea.out_dir.is_some() {
        return Err("--out-dir requires --split-parts".into());
    }
    if ea.usd.as_deref().is_some_and(|p| {
        !p.extension()
            .and_then(|e| e.to_str())
            .is_some_and(|ext| ext.eq_ignore_ascii_case("usda") || ext.eq_ignore_ascii_case("usd"))
    }) {
        return Err("--usd requires an ASCII .usda or .usd path".into());
    }
    let has_glb = if ea.split_parts {
        ea.format == "glb"
    } else {
        ea.out
            .as_deref()
            .and_then(Path::extension)
            .and_then(|e| e.to_str())
            .is_some_and(|ext| ext.eq_ignore_ascii_case("glb"))
    };
    if ea.split_lods && !has_glb {
        return Err("--split-lods requires GLB output".into());
    }
    Ok(ea)
}

fn read_scene(script: Option<&Path>) -> Result<Scene, String> {
    let source = if let Some(path) = script {
        std::fs::read_to_string(path).map_err(|e| format!("read {}: {e}", path.display()))?
    } else {
        let mut source = String::new();
        std::io::stdin()
            .read_to_string(&mut source)
            .map_err(|e| format!("read stdin: {e}"))?;
        source
    };
    let mut scene = Scene::new();
    scene.strict_manifold = true;
    eval_script(&mut scene, Dialect::Pipe, &source)?;
    Ok(scene)
}

fn parent(path: &Path) -> &Path {
    path.parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."))
}

fn collect_asset(
    asset: &CompiledAsset,
    paths: &[PathBuf],
    ea: &ExportArgs,
    base: &Path,
    part: String,
    manifest: &mut KitManifest,
    files: &mut Vec<AssetFile>,
) -> Result<(), String> {
    let mut asset_files = Vec::new();
    let mut file_diagnostics = Vec::new();
    for path in paths {
        let output = prepare_asset(asset, path, ea.split_lods, &ea.verify)?;
        file_diagnostics.extend(output.report.diagnostics);
        asset_files.extend(output.files);
    }
    let mut entry = ManifestAsset::new(part, asset, ea.cfg.pivot, &asset_files, base)?;
    entry.diagnostics.extend(file_diagnostics);
    if !ea.json {
        for d in &entry.diagnostics {
            eprintln!("[{:?} {}] {}", d.level, d.code, d.message);
        }
    }
    manifest.recommended_interchange.import_sockets |= !entry.sockets.is_empty();
    manifest.parts.push(entry);
    files.extend(asset_files);
    Ok(())
}

fn cmd_export(args: &[String]) -> Result<(), String> {
    let mut ea = parse_export_args(args)?;
    let scene = read_scene(ea.script.as_deref())?;
    let split_dir = ea.out_dir.as_deref();
    let primary = ea.out.as_ref().or(ea.usd.as_ref());
    let manifest_path = ea.manifest.clone().or_else(|| {
        split_dir.map(|dir| dir.join("manifest.json")).or_else(|| {
            ea.split_lods
                .then(|| primary.map(|path| path.with_extension("kit.json")))
                .flatten()
        })
    });
    let base = manifest_path
        .as_deref()
        .map(parent)
        .or_else(|| primary.map(|path| parent(path)))
        .unwrap_or(Path::new("."));
    let mut manifest = KitManifest::new(
        ea.cfg.profile,
        ea.verify.grid_cm,
        ea.verify.require_collision,
    );
    let mut files = Vec::new();
    if let Some(dir) = split_dir {
        let mut used = BTreeSet::new();
        for name in scene.part_names() {
            let mesh = scene.get_part(&name).map_err(|e| e.to_string())?;
            ea.cfg.asset_name.clone_from(&name);
            let mut asset = compile_mesh(mesh, scene.unit, &ea.cfg)?;
            let mut suffix = 1;
            while !used.insert(asset.name.to_ascii_lowercase()) {
                ea.cfg.asset_name = format!("{name}_{suffix:02}");
                asset = compile_mesh(mesh, scene.unit, &ea.cfg)?;
                suffix += 1;
            }
            let path = dir.join(format!("{}.{}", asset.name, ea.format));
            collect_asset(&asset, &[path], &ea, base, name, &mut manifest, &mut files)?;
        }
    } else {
        let paths: Vec<_> = ea.out.iter().chain(ea.usd.iter()).cloned().collect();
        let path = paths.first().ok_or("missing output path")?;
        ea.cfg.asset_name = ea.name.clone().unwrap_or_else(|| {
            path.file_stem()
                .and_then(|name| name.to_str())
                .unwrap_or("FormaAsset")
                .to_owned()
        });
        let asset = compile_scene(&scene, &ea.cfg)?;
        let part = if ea.cfg.merge_scene && scene.part_names().len() > 1 {
            asset.name.clone()
        } else {
            scene.last_part_name().unwrap_or(&asset.name).to_owned()
        };
        collect_asset(&asset, &paths, &ea, base, part, &mut manifest, &mut files)?;
    }
    if manifest.parts.is_empty() {
        return Err("scene has no parts to export".into());
    }
    let mut json = serde_json::to_vec_pretty(&manifest).map_err(|e| e.to_string())?;
    json.push(b'\n');
    if let Some(path) = manifest_path {
        files.push(AssetFile {
            path,
            bytes: json.clone(),
            lod: None,
        });
    }
    publish_files(&files, ea.script.as_deref())?;
    if ea.json {
        std::io::Write::write_all(&mut std::io::stdout().lock(), &json)
            .map_err(|e| e.to_string())?;
    } else {
        println!(
            "Exported {} asset(s) to {} file(s)",
            manifest.parts.len(),
            files.len()
        );
        for file in files {
            println!("  {}", file.path.display());
        }
    }
    Ok(())
}

fn cmd_verify(args: &[String]) -> Result<bool, String> {
    let mut path = None;
    let mut json = false;
    let mut options = VerifyOptions::default();
    let mut collision_override = false;
    let mut hull_budget = None;
    let mut material_budget = None;
    let mut args = args.iter().map(String::as_str);
    while let Some(flag) = args.next() {
        let mut value = || {
            args.next()
                .ok_or_else(|| format!("{flag} requires a value"))
        };
        match flag {
            "--profile" => options.profile = Some(ExportProfile::parse(value()?)?),
            "--strict" => options.strict = true,
            "--no-collision" => collision_override = true,
            "--max-hulls" => hull_budget = Some(positive(value()?, flag)?),
            "--max-hull-verts" => options.max_hull_verts = positive(value()?, flag)?,
            "--max-materials" => material_budget = Some(positive(value()?, flag)?),
            "--grid-cm" => options.grid_cm = Some(grid(value()?)?),
            "--json" => json = true,
            flag if flag.starts_with('-') => return Err(format!("unknown flag '{flag}'")),
            filename => set_path(&mut path, filename, "asset path")?,
        }
    }
    options.require_collision = options.profile.is_some() && !collision_override;
    options.max_materials =
        material_budget.unwrap_or(if options.profile == Some(ExportProfile::Mobile) {
            2
        } else {
            4
        });
    options.max_hulls = hull_budget.unwrap_or(if options.profile == Some(ExportProfile::Mobile) {
        8
    } else {
        32
    });
    let report = verify_file_with_options(&path.ok_or("missing asset path")?, &options)?;
    if json {
        println!(
            "{}",
            serde_json::to_string_pretty(&report).map_err(|e| e.to_string())?
        );
    } else {
        println!(
            "{} [{}] meshes={} tris={} colliders={}",
            if report.ok { "PASS" } else { "FAIL" },
            report.format,
            report.meshes,
            report.render_tris,
            report.colliders,
        );
        for d in report.diagnostics {
            println!("  [{:?} {}] {}", d.level, d.code, d.message);
        }
    }
    Ok(report.ok)
}

fn main() {
    let argv: Vec<_> = std::env::args().skip(1).collect();
    let result = match argv.first().map(String::as_str) {
        None | Some("-h" | "--help") => {
            print_help();
            return;
        }
        Some("export" | "verify") if argv.get(1).is_some_and(|v| v == "-h" || v == "--help") => {
            print_help();
            return;
        }
        Some("--mcp") if argv.len() == 1 => run_mcp_stdio().map(|()| true),
        Some("export") => cmd_export(&argv[1..]).map(|()| true),
        Some("verify") => cmd_verify(&argv[1..]),
        Some(cmd) => Err(format!("unknown command '{cmd}'")),
    };
    match result {
        Ok(true) => {}
        Ok(false) => std::process::exit(1),
        Err(error) => {
            if matches!(argv.first().map(String::as_str), Some("export" | "verify"))
                && argv.iter().any(|arg| arg == "--json")
            {
                println!("{}", serde_json::json!({"ok": false, "error": error}));
            }
            eprintln!("ERR: {error}");
            std::process::exit(1);
        }
    }
}
