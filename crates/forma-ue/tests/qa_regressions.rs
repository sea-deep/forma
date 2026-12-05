use forma_core::math::Vec3;
use forma_core::primitives::{make_box, make_extrude_2d};
use forma_core::units::Unit;
use forma_core::Scene;
use forma_lang::{eval_script, Dialect};
use forma_ue::compile::{compile_mesh, compile_scene};
use forma_ue::glb::GlbEmitter;
use forma_ue::hygiene::srgb_to_linear;
use forma_ue::usda::emit_usda_string;
use forma_ue::verify::{verify_glb_bytes, verify_usda_str};
use forma_ue::{
    AssetEmitter, CollisionMode, CompiledAsset, CompiledMaterial, ExportProfile, PivotMode,
    UeExportConfig,
};

fn as_glb(asset: &CompiledAsset) -> Vec<u8> {
    let mut bytes = Vec::new();
    GlbEmitter::default()
        .emit(asset, &mut bytes)
        .expect("emit fixture GLB");
    bytes
}

#[test]
fn cavity_must_be_inside_the_solid_not_just_its_bounds() {
    let outer = make_extrude_2d(
        &[
            (0.0, 0.0),
            (4.0, 0.0),
            (4.0, 1.0),
            (1.0, 1.0),
            (1.0, 4.0),
            (0.0, 4.0),
        ],
        0.0,
        2.0,
        0,
    )
    .expect("extrude L-shaped fixture");
    let mut cfg = UeExportConfig::for_profile("shells", ExportProfile::Nanite);
    cfg.collision.mode = CollisionMode::None;
    cfg.pivot = PivotMode::Origin;
    cfg.compute_tangents = false;

    for (pos, valid) in [
        (Vec3::new(2.0, 2.0, 1.0), false),
        (Vec3::new(0.4, 2.0, 1.0), true),
        (Vec3::new(0.9, 2.0, 1.0), false),
    ] {
        let mut inner = make_box(0.4, 0.4, 0.4, 0);
        inner.translate(pos);
        let mut inner_asset = compile_mesh(&inner, Unit::Meter, &cfg).expect("compile inner cube");
        let inner_prim = &mut inner_asset.lods[0].primitives[0];
        for tri in inner_prim.indices.chunks_exact_mut(3) {
            tri.swap(1, 2);
        }
        for normal in &mut inner_prim.normals {
            *normal = normal.map(|x| -x);
        }
        let mut emitted =
            compile_mesh(&outer, Unit::Meter, &cfg).expect("compile L-shaped outer shell");
        let outer_prim = &mut emitted.lods[0].primitives[0];
        let offset = outer_prim.positions.len() as u32;
        outer_prim.positions.append(&mut inner_prim.positions);
        outer_prim.normals.append(&mut inner_prim.normals);
        outer_prim.uv0.append(&mut inner_prim.uv0);
        outer_prim
            .indices
            .extend(inner_prim.indices.iter().map(|i| i + offset));

        for report in [
            verify_glb_bytes(&as_glb(&emitted)),
            verify_usda_str(&emit_usda_string(&emitted).expect("emit fixture USDA")),
        ] {
            assert_eq!(report.ok, valid, "{pos:?}: {:?}", report.diagnostics);
            if !valid {
                assert!(report
                    .diagnostics
                    .iter()
                    .any(|d| d.code == "RENDER_WINDING"));
            }
        }

        let mut mesh = outer.clone();
        inner.flip_winding();
        mesh.append_mesh(&inner);
        assert_eq!(
            compile_mesh(&mesh, Unit::Meter, &cfg).is_ok(),
            valid,
            "{pos:?}"
        );
    }
}

#[test]
fn merged_normals_follow_each_part_when_names_sort_differently() {
    let mut cfg = UeExportConfig::for_profile("normals", ExportProfile::Nanite);
    cfg.collision.mode = CollisionMode::None;
    let analyze = |flat_name: &str, smooth_name: &str| {
        let source = format!(
            "{flat_name}=cyl(0.5,1,segs=12,at=(-1,0,0))|flat()\n\
             {smooth_name}=cyl(0.5,1,segs=12,at=(1,0,0))|smooth(angle=45)"
        );
        let mut scene = Scene::new();
        eval_script(&mut scene, Dialect::Pipe, &source).expect("build cylinder scene");
        let asset = compile_scene(&scene, &cfg).expect("compile fixture scene");
        std::array::from_fn::<_, 2, _>(|side| {
            asset.lods[0]
                .primitives
                .iter()
                .flat_map(|p| p.positions.iter().zip(&p.normals))
                .filter(|(pos, _)| (pos[0] > 0.0) == (side == 1))
                .map(|(pos, normal)| (pos.map(f32::to_bits), normal.map(f32::to_bits)))
                .collect::<std::collections::BTreeSet<_>>()
        })
    };
    let normals = analyze("a_flat", "z_smooth");
    assert_eq!(normals, analyze("z_flat", "a_smooth"));
    assert_eq!(normals.map(|side| side.len()), [72, 48]);
}

#[test]
fn authored_pbr_survives_export_and_reports_usd_transmission_approximation() {
    let mut scene = Scene::new();
    eval_script(&mut scene, Dialect::Pipe,
        r#"a=box(1,1,1)|mat("lamp",color=(0.3,0.4,0.6,0.8),transmission=0.75,ior=1.25,emissive=(1,0.25,0.1),emissive_strength=2,double_sided=true)"#
    ).expect("build material fixture");
    let mut cfg = UeExportConfig::for_profile("lamp", ExportProfile::Classic);
    cfg.collision.mode = CollisionMode::None;
    let asset = compile_scene(&scene, &cfg).expect("compile fixture scene");
    let glb = as_glb(&asset);
    let report = verify_glb_bytes(&glb);
    assert!(report.ok, "{:?}", report.diagnostics);
    let n = u32::from_le_bytes(glb[12..16].try_into().expect("GLB JSON length field")) as usize;
    let doc: serde_json::Value = serde_json::from_slice(&glb[20..20 + n]).expect("decode GLB JSON");
    let material = &doc["materials"][0];
    let extensions = &material["extensions"];
    assert_eq!(material["doubleSided"], true);
    assert!(
        (material["emissiveFactor"][1]
            .as_f64()
            .expect("emissive green channel")
            - f64::from(srgb_to_linear(0.25)))
        .abs()
            < 1e-7
    );
    assert_eq!(
        extensions["KHR_materials_emissive_strength"]["emissiveStrength"],
        2.0
    );
    assert_eq!(
        extensions["KHR_materials_transmission"]["transmissionFactor"],
        0.75
    );
    assert_eq!(extensions["KHR_materials_ior"]["ior"], 1.25);
    assert_eq!(
        doc["extensionsUsed"]
            .as_array()
            .expect("declared extensions")
            .len(),
        3
    );
    let usd = emit_usda_string(&asset).expect("emit material fixture USDA");
    assert!(usd.contains("inputs:emissiveColor = (2,"));
    assert!(usd.contains("inputs:ior = 1.25"));
    assert!(usd.contains("inputs:opacity = 0.2"));
    assert!(usd.contains("forma:transmission = 0.75"));
    assert!(usd.contains("uniform bool doubleSided = true"));
    let report = verify_usda_str(&usd);
    assert!(report.ok, "{:?}", report.diagnostics);
    assert!(report
        .diagnostics
        .iter()
        .any(|d| d.code == "USD_TRANSMISSION_APPROXIMATED"));

    let legacy: CompiledMaterial =
        serde_json::from_str(r#"{"name":"M_old","color":[1,1,1,1],"roughness":0.5,"metallic":0}"#)
            .expect("deserialize legacy compiled material");
    assert_eq!(legacy.ior, 1.5);
    assert_eq!(legacy.emissive_strength, 1.0);
}
