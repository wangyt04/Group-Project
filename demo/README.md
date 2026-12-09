# 动图与汇报用图

所有图都由本目录的脚本从仓库里的运行结果生成。图像数据不在仓库里，重新生成动图需要本地数据。

| 文件 | 内容 | 生成脚本 |
|---|---|---|
| `presentation_figs/fig1_p5_prune_timeline.png` | P5 近壁点被剪枝的时间线，以及 P1 修复后的测试集 PSNR | `make_presentation_figs.py` |
| `presentation_figs/fig2_p1_gain_and_p4_depth.png` | P1 在 L0–L5 上的增益，以及 P4 近壁深度比 | `make_presentation_figs.py` |
| `presentation_figs/fig3_p7_attenuation_limit.png` | P7 学到的衰减曲线与 Unity 平方反比对比 | `make_presentation_figs.py` |
| `presentation_figs/fig4_li_training_convergence.png` | LI E2 训练 loss 和内在特征相似度 | `make_presentation_figs.py` |
| `presentation_figs/li_latent_light_steering.gif` | LI 在 16 维光照码之间插值的效果（未见过的测试场景） | `../latent_intrinsics/tools/run_latent_probing_and_interpolation.py` |
| `relight_demo.gif` 等 `*.gif` | PR-ENDO 重光照与真值对比动图 | `make_gif*.py` |
| `own_fig9_style.png` | 仿 LI 论文图 9 版式的结果图 | `make_fig9_style.py` |
| `l3_light_decoupling_0020.png` / `.gif` | L3：光源离开相机光心后 PR-ENDO 掉多少分 | `make_l3_light_decoupling.py` |

- 补充分析图（fig6–fig9）还在整理，暂未提交。
- `make_presentation_figs.py` 里的 fig5 用不同测试集上的 PSNR 直接比较 PR-ENDO 和 LI，会误导读者，所以不发布（已加入 `.gitignore`）。
- 论文和官方代码里的示例图放在本地的 `paper_examples/`，属于第三方内容，不进仓库。

## L3：光源与相机解耦的代价

`l3_light_decoupling_0020.png`（2×4）与同名 `.gif` 回答一个问题：**PR-ENDO 在光源绑定相机时的表现，
和光源移开之后的表现，差多少。**

对比的是 PR-ENDO 自己，只变一个量：

- **L0** —— 光源在相机光心上，偏移 (0,0,0)，这是参照条件；
- **L3_\*** —— 光源沿相机的右 / 上 / 前方向平移 d_ref 的倍数。

每格都是 PR-ENDO 对**同一个光源位置**的 Unity 真值算的 PSNR，所以两种条件的分数可以直接比。
每格左上是 `配置 frame PRENDO`，右上是**相对本排最左边那格（绑定条件）的 ΔPSNR**，负数表示偏移后变差。
两排各自以绑定条件开头：第一排是横向推移 0.10 / 0.25 / 0.50，第二排是上移 / 前移 / 后移。

全序列 172 帧，逐帧配对（在每个配置自己的帧集上重算 L0）：

| 光源位置 | n | 绑定 (L0) | 偏移后 | ΔPSNR |
|---|---:|---:|---:|---:|
| 右移 0.10 d_ref | 30 | 41.82 | 36.20 | −5.63 |
| 右移 0.25 | 35 | 41.81 | 33.00 | −8.81 |
| 右移 0.50 | 17 | 40.27 | 31.96 | −8.30 |
| 上移 0.25 | 30 | 41.82 | 33.33 | −8.49 |
| 前移 +0.25 | 30 | 41.82 | 33.43 | −8.40 |
| 后移 −0.25 | 30 | 41.82 | 37.21 | −4.62 |
| **合计** | **172** | **41.67** | **34.32** | **−7.35** |

- **只要光源离开光轴，代价立刻出现并很快饱和**：推 0.10 已经掉 5.6 dB，推到 0.25 掉 8.8 dB，
  再推到 0.50 并没有更差。
- **沿光轴前后移动最便宜**（后移 −0.25 只掉 4.6 dB），因为光源仍在光轴上，照明几何没有本质改变。
- 这里用的是 noshadow 真值。换成带阴影的真值，同样的偏移要掉 13–20 dB（合计 −15.53 dB）——
  PR-ENDO 不建模投射阴影，那部分误差近裁剪修复也救不回来。

图是 1.5× 显示增亮（所有格子同一系数），PSNR 一律在未增亮的原图上计算。
换帧用 `--sweep-frame`，模型预测默认读 `../PR-ENDO-data/P1_download/nonl2`。
