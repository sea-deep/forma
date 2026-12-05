use serde_json::Value;
use std::path::PathBuf;
use std::process::{Command, Output};
use std::sync::atomic::{AtomicUsize, Ordering};

static NEXT_DIR: AtomicUsize = AtomicUsize::new(0);

struct Fixture(PathBuf);

impl Fixture {
    fn new() -> Self {
        let root = std::env::temp_dir().join(format!(
            "forma-ue-cli-{}-{}",
            std::process::id(),
            NEXT_DIR.fetch_add(1, Ordering::Relaxed)
        ));
        std::fs::create_dir(&root).expect("create temporary test directory");
        Self(root)
    }

    fn run(&self, args: &[&str]) -> Output {
        Command::new(env!("CARGO_BIN_EXE_forma-ue"))
            .current_dir(&self.0)
            .args(args)
            .output()
            .expect("run forma-ue test binary")
    }

    fn input(&self) {
        std::fs::write(
            self.0.join("part.forma"),
            "units(\"cm\")\npart = box(120,20,100) | bevel(vertical,4,segs=4)",
        )
        .expect("write Forma-Pipe test input");
    }
}

impl Drop for Fixture {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

#[test]
fn both_formats_and_split_lods_share_deterministic_manifest() {
    let fixture = Fixture::new();
    fixture.input();
    let args = [
        "export",
        "part.forma",
        "--out",
        "models/frame.glb",
        "--usd",
        "models/frame.usda",
        "--split-lods",
        "--manifest",
        "manifest/kit.json",
        "--profile",
        "classic",
        "--pivot",
        "corner",
        "--json",
    ];
    let p = fixture.run(&args);
    assert!(p.status.success(), "{}", String::from_utf8_lossy(&p.stderr));
    let m: Value = serde_json::from_slice(&p.stdout).unwrap();
    assert_eq!(m["schema"], "forma-ue.kit.v1");
    assert_eq!(m["profile"], "classic");
    assert_eq!(m["units"], "cm");
    let asset = &m["parts"][0];
    assert_eq!(asset["pivot"], "corner");
    assert_eq!(asset["materials"][0], "M_default");
    assert_eq!(
        asset["bounds_cm"]["min"],
        serde_json::json!([0.0, 0.0, 0.0])
    );
    assert!(asset["lods"].as_array().unwrap().len() > 1);
    let manifest_dir = fixture.0.join("manifest");
    for f in asset["files"].as_array().unwrap() {
        let path = manifest_dir.join(f["path"].as_str().unwrap());
        let bytes = std::fs::read(path).unwrap();
        assert_eq!(f["sha256"], forma_ue::manifest::sha256_hex(&bytes));
    }
    let second = fixture.run(&args);
    assert!(second.status.success());
    assert_eq!(p.stdout, second.stdout);
    for path in ["models/frame.glb", "models/frame.usda"] {
        let report = fixture.run(&["verify", path, "--profile", "classic", "--strict", "--json"]);
        assert!(
            report.status.success(),
            "{}",
            String::from_utf8_lossy(&report.stdout)
        );
        assert_eq!(
            serde_json::from_slice::<Value>(&report.stdout).unwrap()["ok"],
            true
        );
    }
}

#[test]
fn error_in_a_later_output_keeps_existing_files_and_returns_json() {
    let fixture = Fixture::new();
    fixture.input();
    let primary = fixture.0.join("frame.glb");
    std::fs::write(&primary, b"previous asset").unwrap();
    std::fs::create_dir(fixture.0.join("blocked.usda")).unwrap();
    let output = fixture.run(&[
        "export",
        "part.forma",
        "--out",
        "frame.glb",
        "--usd",
        "blocked.usda",
        "--manifest",
        "kit.json",
        "--json",
    ]);
    assert!(!output.status.success());
    let error: Value = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(error["ok"], false);
    assert!(error["error"].as_str().unwrap().contains("blocked.usda"));
    assert_eq!(std::fs::read(primary).unwrap(), b"previous asset");
    assert!(!fixture.0.join("kit.json").exists());
    assert!(std::fs::read_dir(&fixture.0).unwrap().all(|entry| {
        !entry
            .unwrap()
            .file_name()
            .to_string_lossy()
            .starts_with(".forma-ue-")
    }));
}

#[test]
fn kit_manifest_uses_the_authored_usd_socket_frames() {
    let fixture = Fixture::new();
    std::fs::write(fixture.0.join("box.forma"), "a=box(2,1,3)").expect("write box fixture");
    let exported = fixture.run(&[
        "export",
        "box.forma",
        "--out",
        "box.glb",
        "--usd",
        "box.usda",
        "--manifest",
        "box.json",
        "--sockets",
        "top,front,right",
        "--strict",
    ]);
    assert!(
        exported.status.success(),
        "{}",
        String::from_utf8_lossy(&exported.stderr)
    );
    let json = std::fs::read(fixture.0.join("box.json")).expect("read socket manifest");
    let kit: Value = serde_json::from_slice(&json).expect("parse socket manifest");
    let sockets = kit["parts"][0]["sockets"]
        .as_array()
        .expect("manifest sockets");
    let usd = std::fs::read_to_string(fixture.0.join("box.usda")).expect("read USDA sockets");
    assert_eq!(sockets.len(), 3);
    for socket in sockets {
        let name = socket["name"].as_str().expect("socket name");
        let xform = usd
            .split_once(&format!("def Xform \"{name}\""))
            .expect("socket marker")
            .1;
        let values = xform
            .split_once("quatf xformOp:orient = (")
            .expect("socket quaternion")
            .1;
        let xyz_w: Vec<f64> = values
            .split_once(')')
            .expect("quaternion closing delimiter")
            .0
            .split(',')
            .map(|v| v.trim().parse().expect("quaternion component"))
            .collect();
        let manifest_q: Vec<_> = socket["rotation_xyzw"]
            .as_array()
            .expect("manifest quaternion")
            .iter()
            .map(|v| v.as_f64().expect("manifest quaternion component"))
            .collect();
        assert!(
            manifest_q
                .iter()
                .zip([xyz_w[1], xyz_w[2], xyz_w[3], xyz_w[0]])
                .all(|(a, b)| (a - b).abs() < 1e-6),
            "{name}: {manifest_q:?} vs {xyz_w:?}"
        );
        let [x, y, z, w]: [f64; 4] = manifest_q.try_into().expect("four quaternion components");
        let up = [
            2.0 * (x * z + w * y),
            2.0 * (y * z - w * x),
            1.0 - 2.0 * (x * x + y * y),
        ];
        let expected = if name.ends_with("_top") {
            [0.0, 0.0, 1.0]
        } else if name.ends_with("_front") {
            [0.0, -1.0, 0.0]
        } else {
            assert!(name.ends_with("_right"));
            [1.0, 0.0, 0.0]
        };
        assert!(
            up.iter().zip(expected).all(|(a, b)| (a - b).abs() < 1e-6),
            "{name}: {up:?}"
        );
    }
}

#[test]
fn decomposed_torus_and_cut_pipe_survive_both_formats() {
    let fixture = Fixture::new();
    for (name, source) in [
        ("torus", "a=torus(1,0.3)|smooth(angle=45)"),
        ("pipe", "a=pipe(1,0.6,2)|cut(box(3,0.5,0.5))"),
    ] {
        let input = format!("{name}.forma");
        let glb = format!("{name}.glb");
        let usd = format!("{name}.usda");
        std::fs::write(fixture.0.join(&input), source).expect("write collider fixture");
        let exported = fixture.run(&[
            "export",
            &input,
            "--out",
            &glb,
            "--usd",
            &usd,
            "--collision",
            "decomp",
            "--max-hulls",
            "8",
            "--lods",
            "0.5,0.25",
            "--uv0",
            "lscm",
            "--json",
        ]);
        assert!(
            exported.status.success(),
            "{name}: {}",
            String::from_utf8_lossy(&exported.stderr)
        );
        for output in [&glb, &usd] {
            let checked = fixture.run(&[
                "verify",
                output,
                "--profile",
                "classic",
                "--strict",
                "--json",
            ]);
            assert!(
                checked.status.success(),
                "{output}: {}",
                String::from_utf8_lossy(&checked.stdout)
            );
            let report: Value =
                serde_json::from_slice(&checked.stdout).expect("parse verification report");
            assert_eq!(report["colliders"], 8);
        }
    }
}
