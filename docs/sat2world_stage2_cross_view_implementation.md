# Sat2World 阶段二 · 多视匹配和像方仿射校正

![Ω 主干与粗细射线读取结构图](sat2world_stage2_model_architecture.png)

图中展示 Ω 主干和粗细射线读取。下文第 4 步补充最终采用的相机 token 输出接口。

本阶段用辅助匹配监督学习外观对应，用跨视射线证据训练像方仿射校正。首版的输出为非参考视图的六参数仿射，首视图的有效校正固定为单位阵。高程和稠密三维预测留给后续阶段。

## 数据和坐标

- 每个 epoch 在合并后的 JAX 训练场景中重新组合 3–5 视。随机首视图，先以原生 RGB 的裁块覆盖检查联合足迹 IoU ≥ 0.8，再构造扰动 RPC。图像使用 512×512 原生整数裁切，输入只有 RGB、各图收到的 RPC 和外部高程 h 及其导出的有效掩码。
- 训练以首视图裁块 DSM 的 20% 分位数近似外部 h，加入一份 U[-3,3] m 的高度偏差。先确定裁切覆盖，再在首视图裁块中心以这份外部 h 确立当前 ENU。部署从外部接收 h。
- 每个训练 batch 为非参考视图独立抽取一次扰动。首视图保持干净，其他视图的最大角点扰动均在 3–10 px 内，平移为主。对各视图收到的 RPC 拟合裁块 ENU RPC。干净 RPC、扰动矩阵、监督 DSM、匹配真值都留在数据构造或损失侧。
- 通过同一份观测 ENU RPC 分别在 32×32 的 patch 中心和 128×128 的 4 px 网格中心反投影。每个位置在 [-90, -60, -30, 0, 30, 60, 90] m 的固定 ENU Up 平面采样，将 (E,N,U) 除以 200。细网格每个 patch 对应有序的 4×4 个采样点，张量为 [B,V,128,128,7,3]。归一化几何的原始浮点值、编码和残差差分保留 FP32 精度。

## 前向路径

1. Ω 原生 patch embedding、首视图专用相机 token 和 register token 接收多视原始裁块。前 20 对帧内／跨视子块只编码外观。第 20 对的 patch 特征与现有 4 px 间距的 fine_rgb 支路一起交给辅助匹配头。匹配坐标、置信度和监督窗口仅用于匹配任务。
2. 对所有有向视图对，粗层从第 20 对的 patch 特征得到 Q/K，用 32×32 全图外观注意力读取高维目标射线。对照源射线编码并生成粗几何残差，加入第 21 对之前的 patch token。粗层同时从 RGB 相似度提取目标候选 patch。
3. Ω 第 21–22 对整合粗层信息。细层把第 20 对的 RGB patch 特征广播到每个 patch 的 16 个细位置，再投影到 64 维，并与归一化的 fine_rgb 特征融合。匹配头与两级读取共享这两套 RGB 描述子。细层分别对融合后的细格特征投影得到 Q/K。每个目标候选 patch 内的 16 个位置独立用高维射线作 V。读回的结果保留细格顺序，汇聚为 patch 残差，加入第 22 对输出的 patch token。
4. 第 23–24 对让相机 token 继续吸收几何。粗、细读取产生的 1024 维 patch 残差分别做四象限掩码汇聚，各得到 4096 维。将两尺度汇聚结果与第 24 对的 2048 维相机 token 拼接成最终校正相机 token。仿射头对其中 Ω 部分做原有 MLP 预测，对 8192 维几何部分做高维线性预测，两路相加后按原有规则限制最大格网位移。几何支路保留了成对读取已经形成的高维证据，与匹配坐标、原始中心偏移和行轴编码无连接。
5. 参考视图使用 Ω 原生首视图 token。24 个帧内和 24 个跨视子块的 QKV、输出投影和 MLP 两个线性层均用 rank 8、alpha 16 的 LoRA。共 192 个线性投影、6,291,456 个适配参数。Ω 母权重冻结。
6. 整个 3–5 视组合使用一份 RPC 观测，执行一次共享外观前向和一次粗细几何后段。匹配与仿射损失均回传至共享外观层。

残差以 Ω patch 的 RMS 和配置增益调节量级。进入相机 token 的几何证据使用单独的 FP32 增益和线性读出，保留平移变化对末端回归的影响。粗细层在每个源位置对对应目标视图归一化，显式保留空匹配概率并屏蔽失效样本。跨目标视图加权汇聚，首版还保留相对于干净参考视图的独立读回通道。几何残差只通过跨视外观读取形成。细层只对候选 patch 的局部位置分块计算，训练使用激活重计算。

## 监督和日志

默认设置为 paired_affine: false。总损失由匹配、绝对 5×5 格网和参考正则三项组成，权重分别为 1.0、4.0、0.25。首视图的原始输出用身份格网约束，有效校正固定为单位阵。

每 batch 打印匹配误差 M、绝对仿射误差 A 和同样本恒等基线 I。TensorBoard 记录候选窗口召回率 match_candidate_window_recall，统计预测的前 K 个细化窗口覆盖真实位置的可见查询比例。首 batch 继续输出匹配对照图和仿射校正图。

旧版 A/B 保存配置在 cross_view_rays 为 true 且省略 paired_affine 时沿用原先的双扰动行为。旧版训练的断点续训使用原工作目录中的 config.json。

## 验收

- 用 JAX 原生数据验证 fresh 单观测训练、三至五视、全模块有限梯度，以及首批匹配和仿射图。
- 在相同的固定裁块和 RPC 扰动上比较匹配权重 0.025 与 1.0。测量匹配与仿射分别传到共享层的梯度，同时跟踪候选窗口召回率、M 和 A 相对 I 的变化。

## 单观测方案实测记录

4090 D 完成一个真实 JAX epoch，共 24 个 batch、6 次优化器更新，覆盖 3、4、5 视。日志验证每批只有一份仿射观测。TensorBoard 能读取首批匹配图、仿射图及逐批和逐轮候选窗口召回率。

固定裁块和扰动的 24 步对照中，匹配权重 1.0 的候选窗口召回率由 34.6% 提至 39.9%，匹配误差由 74.11 降至 67.01 px。权重 0.025 的对照最终为 29.4% 和 96.41 px。新权重下绝对仿射误差 3.42 px，恒等基线 3.19 px。单独反传绝对仿射损失时，第 20 对跨视 LoRA、匹配描述子和 fine_rgb 仍有非零梯度。详细结果见 work_dirs/stage2_cross_view_single_obs_accept/acceptance.json。

## 早期 A/B 方案实测记录

- RTX 4090 D 上，9 个实际 JAX batch 覆盖 3、4、5 视。第 3 次更新保存后恢复至第 9 次更新。首批匹配图、两份仿射图、batch 和 epoch 标量均可从 TensorBoard 事件读回。默认 24 组合与四步累积的配置另跑 8 个 batch、2 次更新。原版 Ω 等价性校验的四个输出层最大差均为零。
- 初版仅经 patch 向末端传递几何时，注入残差 RMS 约 0.00046，Ω patch token RMS 约 1.33。只放大残差仍近恒等基线。固定裁块上的线性探针证明高维读出能保留亚像素量级的变化，据此采用第 4 步的相机 token 更新。
- 在一个固定三视 JAX 裁块上随机重抽训练扰动，用 6 组独立 A/B 扰动复测。第 100、120、140 次更新的绝对格网误差分别为 2.61、2.24、4.17 px，恒等基线为 3.38 px。差分误差分别为 2.42、2.12、2.50 px，恒等差分基线为 5.32 px。第 120 步仅交换两个非参考视图的 RGB，观测 A 的误差从 2.33 升至 4.35 px。
- 第 140 步只在评估时屏蔽细层读出，差分误差从 2.50 升至 5.16 px。该步的绝对误差仍有偏差，说明差分响应与绝对校正稳定性需要分别观察。该版本的运行同时记录 A 相对 I 的变化和差分曲线。
- 仓库测试 45 项通过、1 项跳过。可选自由网平差冒烟测试依赖当前工作区缺失的 baseline 包，独立排除。精确指标见 work_dirs/stage2_cross_view_linear_accept/acceptance.json。

## 训练入口

从官方 Ω 预训练权重初始化。fresh 训练将 JAX 的原训练与原验证目录合并，默认每 epoch 24 个随机多视组合。新任务目录保存日志、TensorBoard 事件及 last.pt。

~~~bash
cd '/media/andylau/新加卷/Sat2World'
export PYTHONPATH="$PWD:/media/andylau/新加卷/vggt-omega${PYTHONPATH:+:$PYTHONPATH}"
OMP_NUM_THREADS=4 /home/andylau/anaconda3/envs/geo/bin/python -u -m scripts.phase1_match \
  --config default_configs/enu_stage2_full_4090.yaml \
  --data-root data/jax_data/verified_train_val/Sat2World_train \
  --val-root data/jax_data/verified_train_val/Sat2World_val \
  --merge-val-into-train \
  --omega-weights '/media/andylau/新加卷/vggt-omega/weights/vggt_omega_1b_512.pt' \
  --fresh --epochs 5000 --work-dir work_dirs/stage2_cross_view_single_obs_fresh_5000ep
~~~

~~~bash
/home/andylau/anaconda3/envs/geo/bin/tensorboard \
  --logdir work_dirs/stage2_cross_view_single_obs_fresh_5000ep/tensorboard \
  --host 127.0.0.1 --port 6007
~~~
