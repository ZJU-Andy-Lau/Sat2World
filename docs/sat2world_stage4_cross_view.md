# 阶段四单源跨视渲染

原阶段四默认把 3–4 个源视图的高斯合并，渲染到独立留出视图，与该视图的原始 RGB 计算损失。联合训练也保留阶段三的跨视点一致性和重投影。新增配置在这两类监督之外加入单源光度监督。

每步从有足够有效重叠的源视图中，按样本游标轮换选一个源视图。只用该视图的稠密点和高斯属性构造一组单源高斯，借助目标局部 RPC 投影到同一个留出视图。该目标的 RGB 始终留在监督端。源视图的特征沿用 Ω 对各源视图联合编码后的输出。

单源损失沿用 RGB L1、SSIM 和覆盖约束，通过目标有效像素与源视图固定重叠掩码计算。掩码由目标与源的局部 RPC、裁块边界和输入有效像素决定，渲染 alpha 不参与选择。单源损失系数默认为 0.15，作为渲染总损失内部的权重，同样经过渲染权重和预热。尺度与外观正则由主融合分支处理。没有有效单源重叠时，本步融合渲染和几何仍然训练。

## 启动

```bash
cd "/media/andylau/新加卷/Sat2World"
source /home/andylau/anaconda3/etc/profile.d/conda.sh
conda activate geo
export OMP_NUM_THREADS=2 CUDA_HOME=/usr/local/cuda-11.8 TORCH_CUDA_ARCH_LIST=8.9 MAX_JOBS=2

python -m scripts.stage4_3dgs \
  --config default_configs/enu_stage4_3dgs_cross_view_4090.yaml \
  --data-root ./data/jax_data/verified_train_val/Sat2World_train \
  --val-root ./data/jax_data/verified_train_val/Sat2World_val \
  --omega-weights ./weights/vggt_omega_1b_512.pt \
  --init-from ./weights/stage3_enu_ray_relative_normal_finetune_100ep/last.pt \
  --crops-per-scene 2 --val-crops 6 --workers 2 --epochs 5000 \
  --auto-resume --export --work-dir ./work_dirs/stage4_4090_cross_view_5000ep
```

如需继承已有阶段四权重，`--init-from` 指向该权重，附加 `--geometry-reference ./weights/stage3_enu_ray_relative_normal_finetune_100ep/last.pt` 并使用新工作目录。旧配置仍可在原工作目录精确续训。

## TensorBoard

`train/cross_view/*` 记录每个 epoch 第一个有效配对，`validation/cross_view/*` 记录每次评估第一个有效配对。包含源图、单源渲染、目标真值、误差、alpha 和有效重叠掩码，`pair` 记录源视图与目标视图编号。同一工作目录也提供 `cross_view_loss`、`cross_view_psnr` 和 `cross_view_ssim` 曲线。

样例使用本机 RTX 4090 验证。前 12 个更新全部有有效单源损失，逐步核对总损失确认单源项参与优化。固定验证清单中五个有效目标都产生了单源结果。从第 12 步续训到第 13 步后，训练和验证面板均有新图写入。TensorBoard 网页已实测读到训练和验证共 12 个单源图像标签。样例事件位于 `work_dirs/stage4_cross_view_accept/joint/tensorboard`。
