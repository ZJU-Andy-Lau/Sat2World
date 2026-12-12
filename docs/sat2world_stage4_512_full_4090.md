# 阶段四 512 全像素微调

从 256 网格训练选出的阶段四 `best.pt` 继承几何、Ω LoRA 和高斯头权重。新建优化器、调度器和训练目录。整个阶段三分支继续参与训练，几何选模仍以原阶段三检查点为基准。更改分辨率后使用 `--init-from` 初始化，之后用同一条命令和 `--auto-resume` 恢复本轮优化状态。

## 高斯预测和渲染

- 源图和目标图均使用原始 512×512 RGB 裁块。阶段三仍在 128 网格预测高程和水平残差。阶段四插值这两个量，用已有校正 RPC 在 512 网格重新反投影。高斯属性头在对应像素读取原始 RGB 和 Ω 多视特征。
- `max_gaussians: null` 和 `voxel_m: 0.` 保留每张源图的所有有效像素对应的高斯。三个或四个完全有效的源视图分别得到 786,432 或 1,048,576 个高斯。融合渲染用整组，单源渲染用该源视图的全部有效点。两项 RGB 监督均在原生 512 网格上计算。
- 延续上一轮的高斯尺度。根据当前点数调节参与光栅化的不透明度，设 `r = min(1, N_ref / N)`，单点透明度从 `1-alpha` 变为 `(1-alpha)^r`。参考数量取原 96k 上限和源视图数乘以旧 256 网格面积的较小值。融合和单源分别计算。预测不透明度的原有正则仍作用于补偿前的属性。日志中的 `opacity_density_factor` 和 `raster_opacity_mean` 记录融合字段的实际补偿和光栅化不透明度。
- 保留阶段三几何损失、留出 RPC 相机、融合渲染与单源跨视监督。以固定验证样本检查 PSNR、SSIM、覆盖率和阶段三几何指标。与前一阶段对比渲染指标时使用相同的输出分辨率和有效像素。

## TensorBoard

每个训练 epoch 和每次验证首次输出融合渲染时，从同一套高斯额外生成低视角 RGB。虚拟透视相机从 ENU 东南方向、距水平面 45° 向下观察场景，使用高斯中心的稳健范围自动取景。该视角只参与无梯度可视化。图像位于 `train/render/low_view_rgb` 和 `validation/render/low_view_rgb`。使用 `low_view_elevation_deg` 调整俯角。

## 启动

```bash
cd "/media/andylau/新加卷/Sat2World"
source /home/andylau/anaconda3/etc/profile.d/conda.sh
conda activate geo

export OMP_NUM_THREADS=2 CUDA_HOME=/usr/local/cuda-11.8
export TORCH_CUDA_ARCH_LIST=8.9 MAX_JOBS=2

python -m scripts.stage4_3dgs \
  --config default_configs/enu_stage4_3dgs_512_full_4090.yaml \
  --data-root ./data/jax_data/verified_train_val/Sat2World_train \
  --val-root ./data/jax_data/verified_train_val/Sat2World_val \
  --omega-weights ./weights/vggt_omega_1b_512.pt \
  --init-from ./work_dirs/stage4_4090_256_512_96k_5000ep/best.pt \
  --geometry-reference ./weights/stage3_enu_ray_relative_normal_finetune_100ep/last.pt \
  --crops-per-scene 2 --val-crops 6 --workers 2 --epochs 100 \
  --auto-resume --export --work-dir ./work_dirs/stage4_4090_512_full_100ep
```

```bash
tensorboard --logdir ./work_dirs/stage4_4090_512_full_100ep/tensorboard --host 127.0.0.1 --port 6007
```

## 本机验收

RTX 4090 D 上完成 7 次更新，含 U3 到 U7 的断点恢复。三个源视图时保留 786,432 个高斯，四个源视图时保留 1,048,576 个，单源分支每步使用 262,144 个。两组模型参数均得到有限的非零梯度。实际训练峰值 PyTorch 显存分配 7,852 MiB。TensorBoard 训练与验证均经事件文件核对有 512×512 的低视角图。56 项 ENU 回归测试通过。

固定五个有效留出目标，使用继承的 U5900 权重在同一 512 输出分辨率评估。96k 的融合 PSNR 为 18.586 dB，全像素加密度补偿为 18.648 dB，SSIM 从 0.5402 到 0.5496。这组数值用于确定微调起点。长程提升以本轮训练的固定验证记录为准。
