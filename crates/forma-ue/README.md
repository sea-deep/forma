# forma-ue

Compile Forma-Pipe models into Unreal Engine static mesh assets. The standalone crate targets the UE 5.4–5.6 editor import contract and uses the workspace's existing Rust dependencies.

```sh
cargo build --locked --release -p forma-ue
target/release/forma-ue export --out SM_Crate.glb --usd SM_Crate.usda --manifest kit.json <<'FORMA'
units("cm")
crate = box(120, 80, 100, z0=0) | bevel(vertical, 4, segs=4) | mat("paint", color=(0.4, 0.6, 0.8))
FORMA
target/release/forma-ue verify SM_Crate.glb --profile classic --strict --json
```

Export merges named parts into one multi-material asset by default and preserves their authored shading. Use `--last-part` to export the last assigned part. `--pivot bottom-center` grounds the asset at its horizontal centre, `corner` anchors the minimum corner, and `origin` preserves the authored origin. `--uv0 box` uses a 100 cm repeat by default. Set `--uv-period-cm` to change the physical repeat or use `--uv0 lscm` or `--uv0 preserve`.

| Profile | LOD ratios | Lightmap UV1 | Collision hull limit |
|---|---|---|---|
| `classic` (default) | 1.0, 0.50, 0.25, 0.12 | 128 px | 32 |
| `nanite` | 1.0 | Optional | 32 |
| `mobile` | 1.0, 0.40, 0.15 | 64 px | 8 |

The compiler skips reduction for small meshes. Lightmap charts use a four-texel gutter. If the atlas cannot fit the charts, increase `--lightmap-res` to 128, 256, or 512. Nanite rejects translucent materials and requires the import pipeline to enable Nanite.

- **GLB** uses right-handed Y-up metres. Editor Interchange converts to centimetres. Enable import collision according to mesh name to pick up `UBX_` and `UCX_` nodes. `--split-lods` writes individual GLBs and a kit manifest for assembly in Unreal.
- **USDA** uses right-handed Z-up centimetres. Enable Interpret LODs in the USD Stage importer. Each LOD variant contains a mesh named after the variant. Separate guide meshes use OpenUSD Physics schemas for collision.
- **Verification** covers the formats produced by this exporter. Pass `--profile` for profile-specific gates. Use `--no-collision` when verifying an asset exported without collision and `--strict` to make studio budget warnings fail verification. The kit manifest lists the output paths relative to the manifest, SHA-256 hashes, physical extents, pivot mode, material slots and LODs.

GLB retains authored emission, transmission, IOR, and two-sided material flags. USDA supplies emission and IOR through `UsdPreviewSurface` and approximates transmission as `alpha × (1 − transmission)`. The material also stores the authored alpha and transmission as custom attributes. USDA sidedness applies to the entire LOD mesh when any of its material slots requests two-sided rendering.

## Modular assets and MCP

```sh
target/release/forma-ue export kit.forma --split-parts --out-dir kit --format usda --pivot corner --grid-cm 10
target/release/forma-ue export arch.forma --out SM_Arch.glb --collision decomp --sockets top --vertex-masks
target/release/forma-ue --mcp
```

`--collision decomp` uses a voxel-guided, V-HACD-style plane search with convex hulls built from clipped triangles. `--sockets` accepts comma-separated Forma face tags. Interchange strips the `SOCKET_` prefix on GLB import. USDA sockets are spatial Xform markers for conversion after import. Their local axes match the Z-up kit manifest, with local +Z pointing along the tagged surface normal. `--vertex-masks` writes linear RGBA channels for cavity, edge wear, height, and blend. USD also writes the corresponding named primvars. General-purpose glTF viewers may tint materials because they interpret `COLOR_0` as a base-color multiplier.

The MCP server advertises `ue_profiles`, `ue_export`, and `ue_verify`. Supply exactly one of `code` or `file` to `ue_export`, along with `out`, `usd`, or both. `ue_profiles` returns the available export options and import settings.

## Tests

```sh
cargo test --locked --release -p forma-ue
cargo clippy --locked -p forma-ue --all-targets -- -D warnings
```

With Python's `tiktoken` installed, run `python3 crates/forma-ue/tests/mcp_budget.py target/release/forma-ue` to check the 350-token tool schema budget.
