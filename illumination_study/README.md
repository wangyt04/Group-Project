# illumination_study/ — 光照不均匀对深度估计与高斯重建的影响

用 VR-Caps 三器官重光照数据，走 **EndoDAC 深度估计 → EndoGSLAM 高斯重建** 的完整链条，
测量光照从均匀点光源变为聚光灯时，深度误差和重建质量的变化。

## 先读哪个

| 文件 | 内容 |
|---|---|
| **[`实验说明_中文版.md`](实验说明_中文版.md)** | **主文档。读这一份就够了。** 实验设计、怎么看懂结果、结论、局限、给小组的建议 |
| [`docs/结果详解.md`](docs/结果详解.md) | 完整报告 7 节，每个数字都有出处，含全部统计检验和实现细节 |
| [`docs/设计文档.md`](docs/设计文档.md) | 设计文档 + 修订记录，包括原假设被数据证伪、以及因此新增对照臂的全过程 |
| [`data/key_numbers.json`](data/key_numbers.json) | **所有数字的唯一来源**，由脚本生成，每项标了出处 |

## 一句话结论

直接用交付的图像会得到一个**显著但方向错误**的结论（"光照越不均匀效果越好"，p=0.014）。
那是 A(50,000 cd) 和 B(200,000 cd) 的**曝光差**在起作用，不是均匀性。
把曝光拉平后方向才转为符合预期，但效应小到不显著（p=0.078~0.131）。

## 目录结构

```
illumination_study/
├── 实验说明_中文版.md          ← 主文档
├── docs/
│   ├── 结果详解.md             ← 完整报告
│   └── 设计文档.md             ← 设计 + 修订记录
├── figures/                    ← 6 张图
├── tables/                     ← 结果 CSV + 重建分表
├── data/
│   ├── key_numbers.json        ← 所有数字的唯一来源
│   ├── periph_statistics.json  ← 外围劣化指数的两级配对检验
│   └── probe_*.json            ← 逐序列视场角分解原始数据
└── scripts/
    ├── tools/                  ← 数据转换、推理、评估、作图
    └── hpc/                    ← CX3 的 PBS 作业与同步脚本
```

## 图表清单

| 图 | 内容 | 在主文档的哪一节 |
|---|---|---|
| `fig1_angular_profile.png` | 角向光照廓线：自变量的量化 | §1 |
| `fig2_exposure_vs_nu.png` | 曝光匹配前后的对比，验证只改亮度不改分布 | §2 |
| `fig3_depth_error.png` | 两个臂的深度误差 | §3 |
| `fig4_qualitative_delivered.png` | 图像 / 真值深度 / 预测深度 / 误差图（原样） | 补充 |
| `fig4_qualitative_matched.png` | 同上（曝光匹配后） | 补充 |
| `fig5_recon.png` | 重建质量：真值深度 vs EndoDAC 深度 | §4 |
| `fig6_angle_decomposition.png` | 机理：误差在视场上的分布 | §5 |

## 数据表

| 文件 | 行数 | 内容 |
|---|---|---|
| `tables/illumination.csv` | 36 | 逐场景的 NU、横向不对称、曝光统计 |
| `tables/depth.csv` | 36 | 逐场景深度误差（全局尺度 / 逐帧中位数两种协议） |
| `tables/recon.csv` | 144 | 逐次重建的全部指标 |
| `tables/section4.md` | — | 按 (臂, 深度源, 位姿模式) 分开的完整重建表 |
| `tables/summary.md` | — | 自动汇总 |

## 规模

6 条序列（结肠 / 胃 / 小肠 × 前进 / 贴壁）× 3 种光照 × 2 个臂 × 200 帧。
深度估计 36 组，高斯重建 **144 次**，离轨新视角评估 72 次。
在 Imperial CX3 的 L40S 上执行，torch 2.1.0+cu121。

## 重新生成

主文档 §8 有完整命令。其中 `data/key_numbers.json` 由脚本生成，不要手改：

```bash
cd illumination_study
python scripts/tools/make_key_numbers.py
```
