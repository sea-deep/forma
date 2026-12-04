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
