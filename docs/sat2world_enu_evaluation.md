# Sat2World 独立测试与可视化

`scripts.evaluate_enu` 在一张 CUDA 卡上测试 checkpoint。入口从 checkpoint 读取网络结构，校验本地 Omega 权重与保存时的 SHA-256 和源码版本。阶段三输出匹配、像方仿射、ENU 高程和三维指标。检测到完整高斯头时，还会渲染并评估该高斯场。匹配专用、仿射专用的在线 ENU checkpoint 会报告其具备的指标。

## 启动

在项目根目录运行。以下用独立测试集 `./data/JAX_test.h5` 和阶段四权重路径举例。`--precision auto` 在 V100 选择 FP16，在支持 BF16 的卡上选择 BF16。跨 checkpoint 对照可统一显式指定 `--precision fp16`。

```bash
CKPT=./weights/stage4/last.pt
OUT="./work_dirs/eval_stage4_$(date +%Y%m%d_%H%M%S)"

CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=2 MAX_JOBS=2 \
python -m scripts.evaluate_enu \
  --test-h5 ./data/JAX_test.h5 \
  --checkpoint "$CKPT" --omega-weights ./weights/vggt_omega_1b_512.pt \
  --output "$OUT" --precision auto --workers 2 \
  --crops-per-scene 2 --source-views 3 --heldout-views 2 --rpc both \
  --visualize-per-scene 1
```

将 `CKPT` 改为 `./weights/stage3_enu_ray_relative_normal_finetune_100ep/last.pt` 并改输出目录即可只测几何。几何和 3DGS 若要逐样本比较，使用相同的测试数据、seed、源视图数、留出视图数、裁块数与精度。当只测几何并希望纳入可用视图不足 4 个的场景，可以显式设置 `--heldout-views 0`。应选择未用于训练的数据分割。

TIFF 数据直接将 `--test-h5 ./data/JAX_test.h5` 替换成 `--test-root ./data/JAX_test`。如果要自行打包测试集，执行以下命令。测试入口无需读取训练集或复用训练索引。

```bash
python -m scripts.pack_stage4_h5 ./data/JAX_test ./data/JAX_test.h5 --workers 4
```

| 参数 | 作用 |
| --- | --- |
| `--rpc both` | 同裁块评估原始 RPC 和扰动 RPC，也可用 `clean` 或 `perturbed` 单独评估 |
| `--perturb-px MIN MAX` | 覆盖 checkpoint 的像方扰动范围，checkpoint 无配置时默认 3–10 px |
| `--seed` | 固定场景裁切、视图、目标和扰动，默认 20261215 |
| `--scene-ids 0 3` | 只测指定场景，便于快速只测部分场景 |
| `--crops-per-scene` | 每场景抽取的裁块数，缺省 2。`both` 会在每裁块上评估两个条件 |
| `--heldout-views` | 优先保留指定数量的独立卫星视图，几何覆盖不够时降到一个。视图组需要满足裁块 IoU |
| `--visualize-per-scene` | 每场景每个条件保留几组可视化，缺省 1，0 仅输出指标 |
| `--render-side`、`--prediction-side`、`--max-gaussians` | 覆盖高斯 checkpoint 的渲染分辨率、预测点网格和基元上限。保持缺省可用 checkpoint 配置做直接对照 |
| `--low-view ELEVATION AZIMUTH` | 可重复指定低视角。缺省是 20° 与 45° 仰角、四个方位组合。方位角从北向东顺时针 |
| `--export-gaussians` | 在选中可视化的样本下额外写出 `gaussians.npz` 和 `gaussians.ply` |
| `--workers` | 独立进程并行准备 CPU 裁块。0 为串行 |

## 测试口径

- 裁块按 RPC 和配置中的最小重叠率构造。先确定 3–5 个源视图和 1–2 个独立目标，参考视图留在源组中。两种 RPC 条件共享源 RGB、裁切窗口、参考视图、地面高程、局部 ENU 和目标视图。ENU 高程基准由参考窗口 DSM 得到。评估关闭训练用的外部高度抖动和 ENU 相似变换。RPC-refit checkpoint 保持参考视图的原始 RPC，扰动作用于非参考的源视图。无法完成固定窗口扰动的样本会被记录为失败，配对统计只用两侧成功的样本。
- 匹配使用模型预测的候选及全部有效 patch 查询，计算候选召回、1/2 px 准确率、拒绝前准确率、通过阈值的精度与覆盖率、像素距离分位数。总体保留按查询聚合的 `matching_micro`，逐裁块及逐场景汇总也会输出。
- 仿射以非参考视图 5×5 像方控制网格的欧氏误差评分，同时报告单位变换基线、中心与线性残差。稠密几何报告 Up、XY、XYZ 的 MAE、RMSE、P50、P95、阈值内比例、高程偏差和覆盖率。额外重用模型定义的相对高程、点一致性、重投影和表面法向统计。预测有效点不足时，覆盖率可以直接反映缺失。
- 主渲染评分使用融合点云从独立卫星目标相机渲染，按目标有效像素和固定 RPC 覆盖评分。输出 RGB MAE/RMSE、PSNR、SSIM、RGB 梯度 MAE、透明度覆盖、可对比的渲染 loss 和带支持量的渲染 Up 指标。目标纹理区取有效像素梯度的最高约 20%，高起伏区按高于 DSM 第 20 百分位 8 m 且局部 5×5 高差至少 3 m 定义。两个区域另算 RGB MAE 和 PSNR，并输出像素数。高起伏掩码可能同时涵盖植被与建筑边界。
- 源视图回渲染展示同一个高斯场在输入卫星相机上的结果。低视角为合成观察相机，用来检查空间表面、轮廓和遮挡。两者与独立卫星目标的光度分数分开。
- `summary.json` 保留各项的有效样本数。几何主统计是裁块宏平均，卫星渲染按目标视图宏平均。P50/P95 列是相应逐样本指标的分布。`paired_perturbed_minus_clean` 给出配对差值，同一目标相机在两种条件均成功时才计入渲染配对。失败裁块及失败目标的原因写在逐样本 JSONL。

## 结果目录

每次测试指定一个新目录或空目录。所有结果均写在该目录中。

- `report.md` 可读报告及可视化链接。
- `summary.json` 两种 RPC 条件的总体、分场景及配对统计。
- `run.json` 测试参数、checkpoint 来源和排除场景。
- `samples.jsonl` 逐裁块指标、支持量、视图、窗口及失败原因。
- `visuals/<条件>/scene_<ID>/crop_<编号>/` 保存源图、匹配、仿射误差、每个输入视图的预测高程/DSM/绝对误差拼图和几何 NPZ。带高斯头时，还会保存独立卫星目标的真值、渲染、误差及 alpha 拼图、源卫星回渲染，以及多方位低视角图片。
