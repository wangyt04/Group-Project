# For the VR-Caps owner: what PR-ENDO needs next

This note replies to your `FOR_TEAM_VRCaps` handoff (`START_HERE.md`). Its companion,
`FOR_PRENDO_OWNER.md`, tells the PR-ENDO owner how to consume your export. Section 2,
the interface contract, is identical in both files.

**In short:** your `VRCaps_lumen_100` export is accepted as the baseline dataset, and
nothing in it needs to change before the first training run. We need two things from
you: answers to the seven questions in section 3, and then a small pilot export of
relit ground-truth images (section 4).

## 1. Where we are

| Item | Status |
| --- | --- |
| `VRCaps_lumen_100` (88 train, 12 test, depth, intrinsics, 300,000 init points) | Accepted as the baseline |
| `depth_scale = 1.0`, raw camera-Z depth in the same units as the poses | Accepted. This matches how the PR-ENDO reader uses depth |
| Arbitrary Unity units, millimetres unverified | Accepted for now. Distances will be reported relative to scene size |
| Test indices 7, 15, …, 95 | Accepted for the baseline and the pilot |
| Reliability masks and the optional mask companion | Not used in the first run (see below) |
| Full model loading and training | Not yet run by anyone. The PR-ENDO owner does this next and reports back to you |

The first run uses the unmasked reader because your minimal mask keeps 99.99925% of
pixels, so it cannot change the result measurably. This keeps the first run on the
unmodified code path. The masked run is a later comparison.

## 2. Interface contract (same in both files)

| Topic | Agreed convention |
| --- | --- |
| PR-ENDO code | `SanoScience/PR-ENDO`, commit `ee5362817ccc944292ae43aa9f667386a5ebc069`, plus the VR-Caps reader patch |
| World frame | The frame of `transform_matrix`. Light positions use the same frame |
| Camera frame | OpenGL: +X right, +Y up, looking along −Z. `transform_matrix` is camera-to-world |
| Length unit | One "scene unit" for poses, depth, points and lights. `mm_per_unit` is `null` until verified |
| Depth | Camera-Z depth (along the optical axis, not along the ray), scene units, 0 where there is no surface |
| Depth files | `.exr`, `.tiff` or `.png`. The reader does not read `.npy` |
| Frame names | Zero-padded to 4 digits, matching `file_path` in the JSON |
| Linear images | `.exr`, RGB float, linear radiance, no tone mapping |
| Display images | 8-bit `.png`, made from the linear image by `E(x) = clip(x, 0, 1)^(1/2.2)` |
| Reference distance `d_ref` | Median of all valid training depth values. Light offsets are multiples of `d_ref` |
| Base light | The light used for all training images: a point light at the camera centre |

## 3. Questions for you

Please answer these first. They decide whether the current 88 training images can be
reused for the relighting evaluation or need re-rendering. Short answers are fine.

1. **Render pipeline.** Is the project Built-in, URP or HDRP, and which Unity version?
2. **Light during capture.** Is the capsule light a point light or a spotlight? Where is
   it relative to the camera? What are its intensity, range and cone angles? Were
   shadows on?
3. **Other light.** Was any ambient light, skybox lighting, global illumination or
   reflection probe active?
4. **Image encoding.** How were the RGB files written: a screen capture, or a float
   render target? Was tone mapping, auto exposure or any post-processing active?
5. **Dark fold seams.** What causes the thin dark seams you mention: shadows, ambient
   occlusion, or gaps in the mesh?
6. **Tissue material.** Does it use subsurface scattering or any view-dependent effect
   beyond a standard lit shader?
7. **Longer sequences.** Can you export about 400 frames along one path if needed?

## 4. What we need next: a pilot relighting export

The goal of the project evaluation is to test whether PR-ENDO's simulated relighting
matches what really happens when the light changes. That needs ground-truth images of
the same views under changed light. The pilot is a small version of this, on the 12
test views you already have.

### 4.1 Rendering requirements

Training images and relit ground truth must come from identical settings, differing
only in the light. If the current 88 training images do not meet the settings below,
please re-export them too.

| Setting | Requirement |
| --- | --- |
| Colour space | Linear |
| Tone mapping, auto exposure, all post-processing | Off. Use one fixed exposure for everything |
| Lights in the scene | Exactly one per render. Ambient, skybox and indirect light off |
| Base light | Point light at the camera centre, inverse-square falloff, range at least 20 × `d_ref` |
| Exposure level | Fewer than 1% of training pixels at or above 1.0 in linear values |
| Output | Float render target saved as `.exr`. No screenshots |
| Materials and geometry | Identical for every render |
| Shadows | Two variants where requested: `noshadow` (light casts no shadows) and `shadow` (hard shadows) |

### 4.2 Light configurations

Each configuration is rendered for all 12 test views. Variables not listed keep their
base value. Offsets are along the camera's right axis. Yaw turns the beam toward the
camera's right for positive values.

| Config id | Light type | Change from the base light | Variants |
| --- | --- | --- | --- |
| `L0` | point | None | `noshadow` |
| `L1_s0.5` | point | Intensity × 0.5 | `noshadow` |
| `L1_s2.0` | point | Intensity × 2.0 | `noshadow` |
| `L2_fwd` | spot | Spotlight at the camera centre, pointing forward | `noshadow` |
| `L2_yaw+20` | spot | Same spotlight, beam turned 20° right | `noshadow` |
| `L2_yaw-20` | spot | Same spotlight, beam turned 20° left | `noshadow` |
| `L3_r0.25` | point | Light moved right by 0.25 × `d_ref` | `noshadow`, `shadow` |
| `L3_r0.50` | point | Light moved right by 0.50 × `d_ref` | `noshadow`, `shadow` |
| `L4_red` | point | Colour × (1, 0.5, 0.5) in linear RGB | `noshadow` |

That is 132 images. For the spotlight, use an outer half-angle of 30° and the smallest
inner angle Unity allows, with no cookie. If a moved light ends up outside the lumen or
closer than 0.05 × `d_ref` to a surface, mark that frame `valid: false` and skip it.

### 4.3 Files to add to the dataset folder

```
VRCaps_lumen_100/
└── relight/
    ├── export_settings.json        your answers to section 3 and the actual settings used
    ├── lights.json                 light configurations and per-frame light poses
    ├── depth/0007.exr              depth for each of the 12 test views
    └── gt/<config id>/<variant>/0007.exr
```

`lights.json`:

```json
{
  "mm_per_unit": null,
  "d_ref": 0.0,
  "base_light": {"type": "point", "intensity": 0.0, "color": [1, 1, 1]},
  "configs": [
    {"id": "L3_r0.25", "level": "L3", "type": "point",
     "intensity_scale": 1.0, "color_scale": [1, 1, 1],
     "offset_dref": [0.25, 0, 0], "yaw_deg": 0, "pitch_deg": 0,
     "spot_inner_deg": null, "spot_outer_deg": null,
     "variants": ["noshadow", "shadow"]}
  ],
  "frames": [
    {"config": "L3_r0.25", "frame": "0007",
     "light_pos_world": [0.0, 0.0, 0.0],
     "light_dir_world": [0.0, 0.0, 0.0],
     "valid": true}
  ]
}
```

`offset_dref` is (right, up, forward) in multiples of `d_ref`. `light_pos_world` and
`light_dir_world` are the values PR-ENDO actually uses, so they must be in the world
frame of `transform_matrix`. For point lights, set `light_dir_world` to the camera's
forward direction.

### 4.4 Checks before you send

- [ ] For one view, `L1_s2.0` equals 2 × `L0` pixel by pixel, within 1%. If not, exposure, tone mapping or ambient light is still active.
- [ ] For one view, `L4_red` has the same red channel as `L0` and half its green and blue.
- [ ] `E(L0)` for a test view matches the existing test PNG for that view. If not, the training images need re-exporting under these settings.
- [ ] `L3` `shadow` is never brighter than `L3` `noshadow` at any pixel.
- [ ] For `L3_r0.25`, the distance from `light_pos_world` to the camera centre equals 0.25 × `d_ref`.
- [ ] Every `valid: true` entry in `lights.json` has its EXR files.

## 5. After the pilot

If the pilot runs cleanly end to end, the full protocol follows: about 23 light
configurations, 30 evaluation views, 5 calibration views and two fixed-light
sequences, all held out from training. That needs a longer path than 100 frames,
which is why question 7 asks about 400. The full list is in the relighting evaluation
plan, shared separately.

## 6. What you will get back

The PR-ENDO owner will send you a short report after the first training run: whether
the dataset loaded, the camera counts, the scene scale PR-ENDO computed, test-view
PSNR, SSIM and LPIPS, and any visible problems such as the fold seams.
