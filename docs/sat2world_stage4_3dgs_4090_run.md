# 阶段四 3DGS 本机训练与验收

新训练使用带源颜色约束与几何验收的新配方。本文保留原联合配方及其运行说明。 [最新诊断、配置和启动命令](sat2world_stage4_appearance_stability.md)

## 当前配方

单卡阶段四入口为 `scripts.stage4_3dgs`。默认使用源视图独立的阶段三点图作中心，在同一物理 ENU 中预测高斯属性。模型只编码源 RGB 和相应 raymap。目标 RGB 进入有掩码的图像损失，给定的目标 RPC 用于光栅化。每次优化更新处理一个场景和一个目标。

当前默认是 **`--mode shared` 联合训练、完全留出目标 RGB、原生 RPC 投影、32,000 个候选高斯、128×128 渲染**。阶段三已有的匹配、仿射校正、ENU 高程与点图、射线融合和 Ω LoRA 参数，与高斯头一起更新。固定 Ω 基座权重仍从原文件加载。总目标包含阶段三监督和阶段四渲染损失。源图像仍保持 512×512 原裁块。切换训练模式时使用新的运行目录和优化器。 [实施设计](sat2world_stage4_3dgs_4090_plan.md)

RPC 路径按目标 RPC 直接计算每个中心的像素坐标，用解析 Jacobian 将三维协方差投影到屏幕，调用 gsplat 的 tile 分桶和透射合成。遮挡排序使用从相机控制点估计的局部视线轴。大尺度非线性和排序仍属于局部近似。仿射和虚拟针孔路径使用各自的独立控制点评分，可通过 `--projection` 切换。

## JAX 实验

在本机 RTX 4090 D、PyTorch 2.5.1+cu118、gsplat 1.5.3 上执行。固定验证清单包含六个目标，五个满足 80% 多视重叠条件，场景 5 计入裁块失败。下表的图像指标在五个通过目标的同一固定支持域上计均值。阶段四训练与验证裁块的场景 AOI 边界无交叠。继承的阶段三 checkpoint 此前使用过这些验证区域，结论适用于阶段四留出实验与当前小样本配方选择。

| 128 渲染，冻结几何，从同一阶段三权重训练 60 次更新 | PSNR dB | SSIM | RGB MAE |
| --- | ---: | ---: | ---: |
| 4,000 高斯 | 18.013 | 0.4323 | 0.08750 |
| 8,000 高斯 | 18.553 | 0.4866 | 0.08011 |
| 16,000 高斯 | 18.948 | 0.5286 | 0.07510 |
| 32,000 高斯 | 19.082 | 0.5457 | 0.07289 |

32,000 高斯的 alpha 覆盖为 99.94%，点图三维误差 3.129 m，训练峰值 allocated 显存约 3.8 GiB。各档均完成 60 次有效更新。预算翻倍到 32,000 依然有收益，已比 16,000 时的增幅小。此设置输出 256×256 时，固定清单的 PSNR 为 18.75 dB，SSIM 为 0.4960，目标 Up MAE 为 3.139 m。两个分辨率分别计分。

从 4,000 高斯的第 60 次更新起，以同一预算和新优化器做额外 30 次对照。继续冻结为 18.097 dB / 0.4379，表面联合为 18.066 dB / 0.4358。三维点误差分别约 3.129 m 和 3.147 m。这是早期预算对照的结果。当前启动配方使用共享联合训练，以同时优化阶段三和高斯预测。纯 RPC 点作中心在 128 和 256 评估中都略高约 0.01 dB，默认沿用最终点，使导出和阶段三的最终点图采用相同几何。

相机预检的 12 个尝试中有 10 个裁块通过覆盖条件，三种相机都通过这 10 个裁块的像素门槛。仿射与虚拟针孔平均 p95 误差分别为 0.038 px 和 0.292 px。直接 RPC 的 p95 接近数值往返误差。在同一权重的 4,000 高斯渲染对照中，三种后端的 PSNR 均约为 18.10 dB。

实际训练验收包括以下结果。

- 单高斯 CUDA 前反向通过，合成遮挡方向与已知几何一致。固定留出目标只训练属性 80 次，图像损失从 0.2064 降至 0.1788，PSNR 从 16.80 升至 18.67 dB。
- 4A 训练后继承的 450 个阶段三参数张量逐一相同。仅用渲染目标反传时，高程头和水平点头的梯度范数分别约为 0.280 和 0.102。替换目标 RGB 后，源侧高斯字段逐一完全相同。
- 同组模式从第 2 次更新停止后恢复到第 4 次。裁块、视图及目标顺序与连续训练一致，高斯头参数在测试容差内相同。冻结实验另从第 60 次恢复至第 62 次。
- 无 DSM 的 RGB、RPC、h 推理以及导出重载得到像素一致的渲染。五视推理生成 32,000 个高斯。TensorBoard 已验证有目标 RGB、渲染 RGB、误差、alpha、有效支持、深度和 ENU Up 预览。

当前联合配方用 32,000 个高斯完成了两次真实 JAX GPU 更新。检查点显示匹配、仿射、射线融合、ENU 高程和点图以及 Ω LoRA 均有参数变化，高斯头的四个参数张量均有非零优化器一阶矩。两次更新均记录了几何和渲染损失，峰值已分配显存为 5,086 MiB。相关回归测试 38 项通过。

## 启动训练

从阶段三检查点启动共享联合训练，使用独立目录 `work_dirs/stage4_4090_shared`。这里的数据仍为本机 JAX 样例，共 3 个可用训练场景。在本机原项目目录的阶段四分支上运行。数据、权重和输出均在该目录下。保留目录和命令中的训练、验证参数即可一键续训。短测可附加 `--max-updates 2`，继续长跑时去掉它。阶段四配置的总调度预算由 epoch 数确定。

```bash
cd "/media/andylau/新加卷/Sat2World"
source /home/andylau/anaconda3/etc/profile.d/conda.sh
conda activate geo
export OMP_NUM_THREADS=2
export CUDA_HOME=/usr/local/cuda-11.8
export TORCH_CUDA_ARCH_LIST=8.9
export MAX_JOBS=2

SAT2WORLD_LOCAL="$PWD"
python -m scripts.stage4_3dgs \
  --config default_configs/enu_stage4_3dgs_4090.yaml \
  --data-root "$SAT2WORLD_LOCAL/data/jax_data/verified_train_val/Sat2World_train" \
  --val-root "$SAT2WORLD_LOCAL/data/jax_data/verified_train_val/Sat2World_val" \
  --omega-weights "$SAT2WORLD_LOCAL/weights/vggt_omega_1b_512.pt" \
  --init-from "$SAT2WORLD_LOCAL/weights/stage3_enu_ray_relative_normal_finetune_100ep/last.pt" \
  --mode shared --crops-per-scene 2 --val-crops 6 --workers 2 --epochs 100 \
  --auto-resume --export --work-dir work_dirs/stage4_4090_shared
```

```bash
tensorboard --logdir work_dirs/stage4_4090_shared/tensorboard --port 6006
```

## 推理和重渲染

`scripts.infer_stage4_3dgs` 的 `--scene-spec` 接收 JSON。输入含物理椭球高 `height_m` 和 `sources` 列表。每个源写 `image`、`rpc` 和由 `[top,left]` 表示的 512 裁块原点 `window`。预裁切输入可省略原点。列表首视图为参考。可选的 `target` 接受目标的 `rpc` 和 `window`，或在同一 ENU 内已知的 `K` 和 `w2c`。需要把 K 表达在 512 像素裁块坐标中。

```bash
python -m scripts.infer_stage4_3dgs \
  --scene-spec /path/to/scene.json \
  --checkpoint work_dirs/stage4_4090_shared/last.pt \
  --omega-weights "$SAT2WORLD_LOCAL/weights/vggt_omega_1b_512.pt" \
  --output work_dirs/stage4_4090_shared/inference

python -m scripts.infer_stage4_3dgs \
  --render-export work_dirs/stage4_4090_shared/inference \
  --output work_dirs/stage4_4090_shared/reloaded
```

重渲染需要首次推理已提供目标相机。输出包括 `gaussians.npz`、标准属性形式的 `gaussians.ply`、ENU 元数据 `scene.json` 以及 `surface.npz` 中的米制点图、掩码和像方校正。带目标时还保存相机与 RGB 渲染图。
