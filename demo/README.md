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

- 补充分析图（fig6–fig9）还在整理，暂未提交。
- `make_presentation_figs.py` 里的 fig5 用不同测试集上的 PSNR 直接比较 PR-ENDO 和 LI，会误导读者，所以不发布（已加入 `.gitignore`）。
- 论文和官方代码里的示例图放在本地的 `paper_examples/`，属于第三方内容，不进仓库。
