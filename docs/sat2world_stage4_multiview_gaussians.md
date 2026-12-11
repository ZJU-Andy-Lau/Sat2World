# 阶段四 RGB 与多视特征高斯解码

[当前训练配置](../default_configs/enu_stage4_3dgs_multiview_4090.yaml) 使用一个高斯属性头。它读取源 RGB 和 Ω 第 24 组交替注意力的 patch 特征，直接输出除中心外的 11 维原始属性。

| 张量 | 计算 |
| --- | --- |
| 多视特征 | 每视图 `32×32×2048`。第 24 组帧内与帧间读出按通道拼接。经 LayerNorm、`2048 → 64` 投影和 GELU，在 patch 网格完成投影后对齐至 `128×128`。 |
| 源 RGB | 从原裁块在稠密点的像素中心双线性取色，与 64 维多视特征在同一采样位置拼成 67 维。Ω 直接接收原尺寸裁块。 |
| 尺度、旋转、不透明度、颜色 | 同一个 `67 → 64 → 11` MLP 输出 3 维轴尺度、4 维四元数、1 维不透明度和 3 维 RGB 残差。 |
| 高斯中心 | 从阶段三最终 ENU 点图采样，有相似变换时先恢复物理 ENU。中心参与投影与渲染，属性头的输入为上述 67 维。 |

输出层零初始化，初值为源 RGB、单位四元数、不透明度 0.4，以及固定米制尺度 `(1.0, 1.0, 0.6)`。尺度初值按当前样例原 RGB 基线的典型尺度选定，对所有点和场景使用相同常量。颜色残差保留每通道 0.04 的上限。阶段三内部仍使用 48 通道融合特征和 `fine_rgb`，局部点间距仅为旧属性头的输入。

联合训练采用 `shared`。阶段三原有可训练参数继续参与原损失，渲染梯度从中心回传的系数为 0.10，属性头在读取末层 patch token 时截断该输入路径的渲染梯度。已有阶段四 checkpoint 可以向新结构迁移阶段三几何权重，此时附上 `--geometry-reference` 指定原阶段三基线。新结构的 checkpoint 可完整恢复模型、优化器和调度器。旧实验可沿用各自的配置续训。

## 实验结果

RTX 4090 D 上从原阶段三权重联合训练 200 步，使用三个训练场景和五个有效留出目标，32,000 个高斯，渲染分辨率 128。

| 步数 | PSNR dB ↑ | SSIM ↑ | Alpha 覆盖 ↑ |
| --- | ---: | ---: | ---: |
| 0 | 19.187 | 0.5543 | 99.89% |
| 50 | 18.994 | 0.5572 | 99.59% |
| 100 | 18.114 | 0.5382 | 99.10% |
| 150 | 17.941 | 0.5403 | 98.46% |
| 200 | 16.931 | 0.5124 | 97.06% |

第 200 步的仿射、高程、水平和三维平均误差分别为 1.668 px、2.908 m、0.692 m、3.029 m。阶段三参考对应为 1.705 px、3.003 m、0.718 m、3.129 m。渲染 PSNR、SSIM 和三个目标的 alpha 覆盖未通过门槛，本轮只有用于诊断和续训的 `last.pt`。前一次相同样例及训练步数的 RGB 配置达到 19.233 dB。

同一份 U200 权重在正式验证清单上进一步做输出消融。每次都固定中心、相机和源视图，且保留相同的像素支持。

| 属性输出 | PSNR dB | Alpha 覆盖 |
| --- | ---: | ---: |
| 全部预测属性 | 16.931 | 97.06% |
| 形状与不透明度使用预测，颜色恢复源 RGB | 16.909 | 97.06% |
| 尺度、旋转与不透明度的原始残差乘以 0.25 | 19.100 | 99.69% |
| 尺度、旋转与不透明度恢复初值 | 19.102 | 99.90% |
| 所有属性恢复初值 | 19.232 | 99.90% |

形状与不透明度的联合输出解释了渲染退化的主要部分。这是一组同权重的事后诊断，训练使用的配置仍保留 11 个预测通道的原始计算。

同一新配置已从 U200 续训到 U202。检查 checkpoint 确认 11 个输出通道和阶段三几何权重确实在更新。部署入口读入该 checkpoint 后生成 32,000 个高斯，导出重载渲染逐像素一致。TensorBoard 已回读验证图与验收状态。回归测试 60 项中 59 项通过、1 项跳过。实验产物位于 `work_dirs/stage4_multiview_accept`。

## 本机启动

```bash
cd "/media/andylau/新加卷/Sat2World"
source /home/andylau/anaconda3/etc/profile.d/conda.sh
conda activate geo
export OMP_NUM_THREADS=2 CUDA_HOME=/usr/local/cuda-11.8 TORCH_CUDA_ARCH_LIST=8.9 MAX_JOBS=2

python -m scripts.stage4_3dgs \
  --config default_configs/enu_stage4_3dgs_multiview_4090.yaml \
  --data-root ./data/jax_data/verified_train_val/Sat2World_train \
  --val-root ./data/jax_data/verified_train_val/Sat2World_val \
  --omega-weights ./weights/vggt_omega_1b_512.pt \
  --init-from ./weights/stage3_enu_ray_relative_normal_finetune_100ep/last.pt \
  --crops-per-scene 2 --val-crops 6 --workers 2 --epochs 1000 \
  --auto-resume --export --work-dir ./work_dirs/stage4_4090_multiview

tensorboard --logdir ./work_dirs/stage4_4090_multiview/tensorboard --port 6006
```
