# For the PR-ENDO owner: consuming the VR-Caps export

This note sits alongside the VR-Caps owner's `FOR_TEAM_VRCaps` folder (`START_HERE.md`).
Its companion, `FOR_VRCAPS_OWNER.md`, tells the VR-Caps owner what to export next.
Section 2, the interface contract, is identical in both files.

**In short:** train PR-ENDO on `VRCaps_lumen_100` with the unmasked reader, send the
report in section 5 back to the VR-Caps owner, then prepare the relighting evaluation
script while the pilot relighting export is being made.

## 1. Where we are

| Item | Status |
| --- | --- |
| `VRCaps_lumen_100` (88 train, 12 test, depth, intrinsics, 300,000 init points) | Received. Input checks passed on the VR-Caps side |
| Full model loading and training | **Not yet run by anyone. This is your first task** |
| Reliability masks | Present, ignored by the unchanged reader |
| Optional mask companion | Not applied for the first run (see below) |
| Relit ground-truth images | Not yet exported. Requested as a pilot in `FOR_VRCAPS_OWNER.md` |

The first run stays unmasked because the minimal mask keeps 99.99925% of pixels, so
it cannot change the result measurably, and the companion modifies `train_viewdir.py`.
Running the unmodified path first gives a clean baseline. Apply the companion later
only if you want the masked comparison, following its own README.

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

## 3. Task 1: first training run

### 3.1 Before training

Check these against the folder. This note was written from `START_HERE.md` alone,
without the dataset itself, so each one is a real check, not a formality.

- [ ] The checkout is at commit `ee53628` and the VR-Caps reader patch is applied (`grep vrcaps scene/dataset_readers.py` finds the reader).
- [ ] The layout matches what the reader expects: `transforms.json`, `transforms_test.json`, `train_views/`, `depth_train/`, `test_views_1/`, `init_point_cloud.ply`, `prendo_config.json`.
- [ ] Depth files are `.exr`, `.tiff` or `.png`. "Float depth" stored as `.npy` will not load.
- [ ] `prendo_config.json` has `depth_scale: 1.0`.
- [ ] The dataset path contains `VRCaps` and does not contain `C3VD` or `Rotate`. The loader picks the reader from the path, and `C3VD` is tested first.

### 3.2 Commands

These are the official RotateColon settings.

```bash
D=<path>/VRCaps_lumen_100
M=output_VRCaps_lumen_100

python train_viewdir.py -s "$D" --model_path "$M" --eval --iteration 30000 \
  --lambda_depth 0.2 --lambda_norm 0.1 --albedo_loss_weight 1.0 \
  --densification_interval 1000 --opacity_reset_interval 3000 \
  --densify_from_iter 1000 --densify_until_iter 10000 \
  --mlp_lr 0.0005 --grid_lr 0.0005 --end_diffuse_loss_iter 20000 \
  --K_normals 30 --diffuse_loss_weight 0.01

python render.py -s "$D" --model_path "$M" --eval --skip_train --iteration 30000
```

On the Imperial HPC, load `Miniforge3/24.11.3-0 CUDA/12.1.1 GCC/11.3.0` and activate
the `prendo` environment first. The CUDA extensions there are built for L40S, A40 and
A100.

### 3.3 Scene scale

The dataset is in arbitrary Unity units, and several PR-ENDO settings assume a scene
of roughly RotateColon's size. Record these two numbers from the first run:

| Quantity | RotateColon, for reference | How to get it |
| --- | --- | --- |
| Depth range | About 0.5 to 2.8 | Min, median and max of the training depth files |
| Scene radius | 0.775 | `scene.cameras_extent` after loading |

If VR-Caps differs by more than about a factor of 5 either way, expect trouble: the
depth loss uses a Huber threshold of 0.2 in these units, and Gaussian sizes are capped
relative to the scene radius. Do not ask for a re-export in that case. The fix is a
single scale factor in the reader, applied to poses, depth and points together.

## 4. Task 2: prepare the relighting evaluation

While the VR-Caps owner makes the pilot export, write the evaluation script. The pilot
has 9 light configurations on the 12 test views. Use views `0007` and `0055` for
calibration and the other 10 for metrics.

### 4.1 Inputs you will receive

```
VRCaps_lumen_100/relight/
├── export_settings.json
├── lights.json                 configs, and per-frame light_pos_world / light_dir_world
├── depth/0007.exr
└── gt/<config id>/<variant>/0007.exr      linear EXR; variant is noshadow or shadow
```

### 4.2 Mapping a light configuration to PR-ENDO

The shading function is `compute_lighted_rgb` in `scene/gaussian_model.py`.

| Argument | Value |
| --- | --- |
| `camera_center` | The view's camera centre |
| `light` | The trained light parameters, with element 0 (intensity) multiplied by `intensity_scale` |
| `light_center_sep` | `light_pos_world` |
| `light_rot` | Point light: `None`. Spotlight: any rotation matrix whose third column is `light_dir_world` |
| `spotlight_attenuation_power` | Spotlight only: the calibrated exponent `n` |
| `iter` | 30000 |

Three things to get right:

- **Never pass `light_rot` for a point light.** The code blacks out the half-space behind the beam axis whenever `light_rot` is given, even with exponent 0.
- **Colour** is applied outside the function. The output is display-space, so convert to linear with a power of 2.2, multiply by `color_scale`, then encode with `E`.
- **The spotlight exponent `n`** is fitted, not assumed. On the calibration views, divide the linear `L2_fwd` image by the linear `L0` image. Both lights sit at the camera centre, so the ratio depends only on each pixel's angle α from the optical axis. Fit `n` so that `cos(α)^n` matches that ratio by least squares, and record the residual.

### 4.3 Metrics

For each view and configuration there are four images: ground truth under the test
light (G) and the base light (G₀), and PR-ENDO under the test light (P) and the base
light (B).

| Metric | Definition | Why |
| --- | --- | --- |
| PSNR, SSIM, LPIPS (VGG) | P against G, display space, pixels with depth > 0 | Image quality |
| Baseline | B against G | The score for doing no relighting at all |
| Gain | Metric(P, G) minus Metric(B, G) | Relighting must beat doing nothing |
| Reference ceiling | PSNR(B, G₀) | Relighting cannot be better than reconstruction |
| Ratio error and correlation | Compare `ln(Y(P)/Y(B))` with `ln(Y(G)/Y(G₀))` in linear space, on unsaturated pixels brighter than 0.01 | Tests the lighting change alone, with reconstruction error cancelled |
| Shadow split | For `L3`, score against `noshadow` and `shadow` separately | PR-ENDO has no shadows, so this separates shading error from missing shadows |

Report raw values with no brightness alignment. Y is linear luminance,
0.2126 R + 0.7152 G + 0.0722 B.

### 4.4 Checks on the calibration views

Run these before computing any metrics. A failure means a convention mismatch, not a
PR-ENDO error.

| Check | Pass condition |
| --- | --- |
| Colour space | PSNR(B, G₀) on calibration views is within 1 dB of the test-view PSNR from task 1 |
| Yaw sign | `L2_yaw+20` scores higher rendered with +20° than with −20° |
| Offset sign and frame | `L3_r0.25` scores higher with `light_pos_world` than with the offset negated |
| Intensity | `L1_s2.0` ground truth is 2 × `L0` within 1% |

### 4.5 Outputs

```
eval_relight/VRCaps_lumen_100/<date-time>/
├── config.json          commit, training command, iteration, fitted n, thresholds
├── calibration.json     n, fit residual, results of the four checks
├── per_image.csv        one row per view, config and reference variant
├── summary.csv          mean and standard deviation per config and variant
├── pred/<config id>/<frame>.png
└── panels/<config id>/<frame>.jpg     G₀, G, P, |P − G| × 4, ratio error
```

## 5. Report back to the VR-Caps owner

Send this after task 1. It is the confirmation their handoff is waiting for.

| Field | Value |
| --- | --- |
| Dataset loaded without changes | yes / no, with the error if no |
| Train and test cameras loaded | expected 88 and 12 |
| Depth min, median, max | |
| Scene radius (`cameras_extent`) | |
| Test PSNR, SSIM, LPIPS at 1,000, 10,000 and 30,000 iterations | |
| Training time and GPU | |
| Masks used | no (first run) |
| Visible problems in the renders | for example the dark fold seams, floaters, blur |
| Anything that had to be changed to make it run | |

## 6. After the pilot

The full protocol has about 23 light configurations, 30 evaluation views, 5
calibration views and two fixed-light sequences. It is specified in the relighting
evaluation plan, shared separately. The script from task 2 should need no changes for
it beyond reading more configurations.
