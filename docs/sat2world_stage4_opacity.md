# 阶段四高斯不透明度保护

在旧训练第 1300 步，固定 ENU 中心、校正、相机和验证清单，仅把高斯不透明度复位到 0.4，留出 PSNR 从 17.228 回升到 19.162 dB，alpha 覆盖从 98.10% 回到 99.76%。单独复位尺度、颜色和旋转的 PSNR 收益分别为 0.288、0.204 和 0.134 dB。

## 训练调整

- 高斯头继续只读取源 RGB 与 Ω 末层多视 patch 特征，并联合预测所有非位置属性。单高斯不透明度由 `0.4 + 0.04 × tanh(raw)` 给出，同时训练其输出通道。0.4 沿用原配置的初始化值，0.04 为本次配置的可学习修正幅度。
- 训练损失新增 `0.05 × mean(|opacity - 0.4|)`。目标固定支持区域内的渲染 alpha 阈值从 0.70 提为 0.90，覆盖惩罚系数从 0.08 提为 0.30。前者约束单高斯，后者约束合成结果。
- 将原有对数尺度和四元数残差幅度收窄至原上限的 0.05 倍，颜色残差由 0.04 收窄到 0.01。形状、不透明度、颜色仍由同一个高斯头联合回归，阶段三几何监督和 checkpoint 验收规则沿用多视配置。
- TensorBoard 增加 `gaussian_opacity_mean` 和 `opacity_deviation`，配合已有的 `alpha_mean`、`alpha_coverage`、`psnr` 观察单高斯和渲染结果。记录的 `render_loss` 仍是 RGB、SSIM、覆盖和尺度四项之和，实际优化的 `weighted_render_loss` 同时包含颜色与不透明度锚定。

## 本机对照

同一 RTX 4090、阶段三初始权重、固定验证清单和 5000 epoch 学习率计划。样例包含三个训练场景与五个有效留出目标。下表比较第 150 步，初始化 PSNR 为 19.187 dB。

| 配置 | PSNR ↑ | 渲染平均 alpha ↑ | 通过当前验收 |
| --- | ---: | ---: | --- |
| 旧多视头 | 17.930 dB | 0.9045 | 否 |
| 不透明度限幅、锚定和更强覆盖监督 | 18.705 dB | 0.9478 | 否 |
| 上述方案再加 0.15 倍形状残差 | 19.054 dB | 0.9661 | 否 |
| 最终配置，0.05 倍形状残差与 0.01 RGB 残差 | 19.286 dB | 0.9745 | 是 |

最终配置在第 150 步将同配置的 `render_loss` 从 0.1613 降至 0.1591，并将四项平均几何误差降至 1.682 px、2.947 m、0.710 m、3.073 m。第 200 步 PSNR 为 19.268 dB，同一步旧配置为 16.935 dB。合成 alpha 覆盖为 99.83%，同一步旧配置为 97.06%。第 200 步一个留出目标的仿射误差超过单目标容差，保留第 150 步为 `best.pt`。断点恢复到第 202 步后重新通过验收，PSNR 为 19.263 dB。

覆盖项阈值与权重有调整，跨配置比较 PSNR、SSIM、合成 alpha 和几何误差。正式配置与最终实验配置经加载后逐项一致。验收权重导出的 32,000 个高斯不透明度范围为 0.3603–0.4322，尺寸对数修正幅度最大为 0.0499。TensorBoard 已回读新增统计，权重检查确认续训时 11 个属性通道继续更新。回归测试通过 61 项，跳过 1 项。这些实验覆盖当前样例的短程训练。

## 本机启动

使用阶段三权重初始化新的阶段四高斯头。在同一个新工作目录重跑下面的命令可以自动恢复这轮训练。

```bash
cd "/media/andylau/新加卷/Sat2World"
source /home/andylau/anaconda3/etc/profile.d/conda.sh
conda activate geo
export OMP_NUM_THREADS=2 CUDA_HOME=/usr/local/cuda-11.8 TORCH_CUDA_ARCH_LIST=8.9 MAX_JOBS=2

python -m scripts.stage4_3dgs \
  --config default_configs/enu_stage4_3dgs_opacity_4090.yaml \
  --data-root ./data/jax_data/verified_train_val/Sat2World_train \
  --val-root ./data/jax_data/verified_train_val/Sat2World_val \
  --omega-weights ./weights/vggt_omega_1b_512.pt \
  --init-from ./weights/stage3_enu_ray_relative_normal_finetune_100ep/last.pt \
  --crops-per-scene 2 --val-crops 6 --workers 2 --epochs 5000 \
  --auto-resume --export --work-dir ./work_dirs/stage4_4090_multiview_opacity_5000ep
```
