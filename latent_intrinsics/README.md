# Latent Intrinsics 在 VR-Caps 上的复现

复现 NeurIPS 2024 论文 *Latent Intrinsics Emerge from Training to Relight*（Zhang et al.），数据接口见
《VR-Caps 数据接口：Latent Intrinsics 重光照复现》。官方代码：`xiao7199/Latent_Intrinsics`，commit `dcc4385`。

## 目录

| 路径 | 内容 |
|---|---|
| `tools/check_li_data.py` | 数据验收（接口文档第 9 节检查 1–8） |
| `tools/make_eval_pairs.py` | 生成固定的评估配对表 |
| `tools/make_official_layout.py` | 把我们的数据用符号链接摆成官方代码要的目录结构，供训练用 |
| `eval_li.py` | 评估脚本：读配对表，跑模型，算论文指标和我们的补充指标 |
| `tools/light_pair_stats.py` | 统计每对光照之间图像实际变化多少（全局增益能解释多少） |
| `eval_pairs/LI_VRCaps_v1_test.csv` | D1 测试配对：10 场景 × 25 光 × 12 参考 = 3000 对，种子 0 |
| `eval_pairs/LI_VRCaps_v1_D2_test.csv` | D2 测试配对：50 场景 × 25 光 × 12 参考 = 15000 对，种子 0 |
| `runs/D1_acceptance/`, `runs/D2_acceptance/` | D1、D2 数据验收结果 |
| `patches/` | 官方代码的三个补丁：可变光照数、bf16 与 NaN 保护、训练日程可配置 |
| `hpc/train_e2.pbs` | E2 训练（CX3，PBS）；`hpc/eval_learning_curve.pbs` 评估各保留 epoch |
| `runs/E2_D2_short36_ep35_{model,ema}/` | E2 最终权重在 D2 测试集上的完整评估 |
| `runs/overnight_ablations/` | 补充分析（初步，未独立复核），见下文 |
| `official/` | 官方代码克隆（不进仓库，见下面的准备步骤） |
| `checkpoints/` | 权重（不进仓库） |

## 准备

```bash
cd latent_intrinsics
git clone https://github.com/xiao7199/Latent_Intrinsics.git official   # 用到 official/unets.py
pip install -r requirements.txt
```

本地可以直接用 `../relight_eval/.venv`（已装 torch、scikit-image、OpenEXR），Mac 上会自动用 MPS。

## 1. 验收数据

```bash
python -I tools/check_li_data.py /path/to/LI_VRCaps_v1 --out runs/D1_acceptance/checks.json
```

D1（2026-11-25）检查 1–8 全部通过。检查 5 只用挂在相机中心的 14 种光：移位光会移动阴影，
相位相关的峰值会偏离 0，即使相机没动。

## 2. 评估配对

```bash
python -I tools/make_eval_pairs.py /path/to/LI_VRCaps_v1 eval_pairs/LI_VRCaps_v1_test.csv
```

每个测试场景 s、每种光 a，配 12 个参考：另一个测试场景 s′ 在光 b（b ≠ a）下的图。模型输出 s 在 b 下的
预测，真值是 s 在 b 下的渲染。这和官方 `main_relight.py` 的做法相同（每轮每张输入随机配一个参考，
共 12 轮），只是种子固定，所有模型用同一份。

## 3. 评估（E1、E2、E3 都用这个）

```bash
python eval_li.py --data /path/to/LI_VRCaps_v1 --pairs eval_pairs/LI_VRCaps_v1_test.csv \
    --ckpt checkpoints/<权重>.pth.tar --out runs/E1_mit_zero_shot
```

- 预处理和官方测试一致：短边缩到 256，中心裁 256 × 256，归一化到 [−1, 1]。640 × 512 的图左右各裁掉 32
  像素。官方 UNet 有固定 256 × 256 的位置编码，只能在这个尺寸上跑。
- 默认评估 `state_dict`（和官方一致），`--weights ema` 改用 EMA 权重。
- 找不到权重会直接报错（官方脚本这时会静默用随机权重跑完）。
- `--random-weights` 用未训练的网络跑通流程，只用于测试，结果没有意义。
- 输出：`per_pair.csv`、`summary.csv`（总体 + 按目标光类别）、`summary_by_target_light.csv`、`run.json`、
  `panels/`（输入、参考、预测、真值、误差）。

### 指标

| 指标 | 定义 | 来源 |
|---|---|---|
| `rmse`, `ssim` | 在 [−1, 1] 上算；SSIM 用 skimage，`data_range=2` | 论文 Table 1，官方 `eval_utils.eval_relight` |
| `rmse_shift`, `ssim_shift` | 每个通道先减去预测与真值的平均差 | 官方代码里的 "correct" 版本（加法平移，不是缩放） |
| `rmse_scale`, `ssim_scale` | 每个通道在 [0, 1] 上做最小二乘缩放 | 接口文档写的校正方式 |
| `psnr`, `psnr_changed` | 显示空间 PSNR；后者只算光照变化超过 0.05 的像素 | 和 PR-ENDO 评估一致 |
| `ratio_corr`, `ratio_rmse`, `ratio_bias` | 目标光 / 输入光的对数亮度比，预测对真值；真值和分母都用线性 EXR | 和 `relight_eval/compare.py` 一致 |
| `ratio_cover` | 参与比值指标的像素比例 | |
| `*_input` | 同一指标，预测换成未改动的输入图 | 论文 Table 1 的 Input Img 行 |

所有结果按目标光类别分组：base（0）、intensity（1–2）、direction（3–9）、position（10–16）、
colour（17–19）、combined（20–24）。

## 已知问题

1. **官方权重链接失效。** README 里的 Google Drive 链接在 2026-11-25 返回 404。仓库 issue #2、#3 显示
   权重文件名是 `140.pth`（第 140 个 epoch）。需要用浏览器登录后再试，或者联系作者。
2. **D1 图像很暗。** 平均 8 位亮度 19/255，在 [−1, 1] 里平均 −0.88；L0 线性亮度中位数 0.0018。
   后果：
   - 论文的指标区分不了好坏。冒烟测试里，未训练的网络做完缩放校正后 SSIM 有 0.978，什么都不做的输入图是
     0.993。应以 `psnr_changed` 和 `ratio_*` 为主。
   - 比值指标的亮度阈值从 `relight_eval` 的 0.01 降到 0.001，否则只剩 2% 的像素。
   - 建议 D2 用 EV22（亮 2 倍）：按 D1 估算，只有 0.4% 的图饱和像素超过 1%。
3. **单卡训练可能复现不了。** issue #2 有人单卡加梯度累积训练，结果和官方权重差很多；作者说只测试过
   多卡。官方用 4 卡、每卡 batch 64，logdet 正则项会跨卡汇总协方差，对总 batch 大小敏感。
4. **官方测试数据路径写死**在 `eval_utils.py`（作者服务器的路径），所以评估用我们自己的 `eval_li.py`，
   只复用官方的模型结构。

## 训练（E2，在 HPC 上）

```bash
# D2: --exclude N60_ drops the nine narrow spots (66-83 % of pixels near black); needs patches/loader_variable_lights.patch
python -I tools/make_official_layout.py /path/to/LI_VRCaps_v1 /path/to/li_official_layout --exclude N60_
cd official
torchrun --nproc_per_node=<GPU 数> main_cls.py --data_path /path/to/li_official_layout/train \
    --reg_weight 1e-4 --intrinsics_loss_weight 1e-1 --epochs 120 --batch_size 64 \
    --learning_rate 2e-4 --weight_decay 1e-2 --resume
```

- 参数和官方 `srun.sh` 相同。官方 `main_cls.py` 把 epoch 数写死为 120；打上 `patches/main_cls_vrcaps_all.patch` 后 `--epochs`、`--noise_off_epoch`、`--keep_every` 才生效。
- 符号链接让官方代码读我们的无损 PNG，不经过 JPEG 压缩。
- 权重存在 `official/checkpoint/<参数组合>/last.pth.tar`，每 2 个 epoch 存一次。
- D1 只有 80 个训练场景（论文 985 个），D1 上的训练只用来确认流程，正式结果等 D2。

## E2 结果（D2，2026-12）

训练设置：官方 `dcc4385` + `patches/` 三个补丁；D2 训练集 900 场景，去掉 9 种 60° 窄光束（`--exclude N60_`），
225,000 张图；1 × L40S，每卡 batch 32，36 个 epoch（第 18 个 epoch 关掉输入噪声，每 6 个 epoch 保留一份权重），
bf16，共 253,116 步，没有出现数值异常（非有限值）的步。loss 0.121（epoch 0）→ 0.031（epoch 35）。

```bash
python -I eval_li.py --data data/LI_VRCaps_v1 --pairs eval_pairs/LI_VRCaps_v1_D2_test.csv \
    --ckpt checkpoints/E2_D2_short36_1gpu/35.pth.tar --trust-pickle --weights ema --out runs/E2_D2_short36_ep35_ema
```

D2 测试集 15,000 对，`psnr`（dB）；"输入图"一列是把未改动的输入图当预测得到的同一指标：

| 目标光类别 | 对数 | model | EMA | 输入图 | ratio_corr（EMA） |
|---|---:|---:|---:|---:|---:|
| 全部 | 15000 | 27.24 | **27.41** | 23.71 | 0.52 |
| base（L0） | 585 | 32.17 | 32.53 | 26.70 | 0.69 |
| direction（L2） | 2956 | 27.43 | 27.63 | 23.81 | 0.58 |
| position（L3） | 3613 | 30.73 | 30.97 | 26.00 | 0.66 |
| combined（C_） | 2397 | 29.38 | 29.60 | 25.07 | 0.63 |
| narrow_spot（N60_，训练时未见） | 5449 | 23.35 | 23.40 | 21.22 | 0.31 |

- EMA 权重在所有类别上都略好于原始权重。
- 未训练网络（`--random-weights`）在 500 对分层样本上 `ratio_corr` 也有 0.44，所以这个指标的基数偏高，主要看 PSNR 增益。
- 窄光束最弱：这些图 66–83% 的像素接近全黑（见 `runs/overnight_ablations/d2_light_radiometric_audit.csv`），而且训练时没见过。

## 补充分析（`runs/overnight_ablations/`，初步）

由 `tools/run_overnight_baselines_and_ablations.py` 和 `tools/run_latent_probing_and_interpolation.py` 生成，
在上面的评估结果和 D2 测试图上做二次统计，还没有独立复核。

- **经典基线**（`d2_baselines_vs_e2_table.csv`）：在非窄光束的 9,551 对上，E2 EMA 的 `psnr_changed` 是 28.13 dB，
  高于按参考图做 Reinhard 颜色迁移（26.05）和用真值求每通道最优全局缩放的上限（25.92）。
- **光照类别转移矩阵**（`li_5x5_transition_matrix.csv`）：按输入光类别 × 目标光类别统计增益。
- **光照码探针**（`tools/run_latent_probing_and_interpolation.py`）：把 50 个测试场景 × 25 种光编码成 16 维光照码
  （`d2_test_extrinsics_50x25x16.npy`），做检索、线性探针和多参考平均。结果还在整理，暂未提交；
  脚本生成的插值动图见 `demo/presentation_figs/li_latent_light_steering.gif`。
- **D2 亮度审计**（`d2_light_radiometric_audit.csv`）：每种光的平均亮度、近黑像素和饱和像素比例。
- `prendo_p1_l2_steering_decomposition.csv` 和 `ablation_summary.json` 里的阴影回归是对 PR-ENDO P1 结果的再分析，
  放在这里是因为同一个脚本生成的。

