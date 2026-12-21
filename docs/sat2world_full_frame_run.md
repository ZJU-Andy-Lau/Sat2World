# 全幅推理与训练扰动使用说明

适用于原生 512 像素裁窗的 ENU 阶段三、阶段四。数学推导见 [整景推理方案](sat2world_full_frame_inference_plan.md)。以下记录本次实现和实际测试范围。

## 1. 推理

在仓库根目录运行。环境沿用 geo，另需 pyproj 3.x，阶段四需要 gsplat。首次运行阶段四将提前初始化 CUDA 扩展，兼容默认 ASCII 编码的 Linux 容器。也可在启动时设置 `PYTHONUTF8=1`，避免 PyTorch JIT 读取含 UTF-8 字符的 CUDA 源码时出现 UnicodeDecodeError。只使用来自可信来源的权重和推理缓存。

### 从原始 JAX 全幅 RGB/XYZ 整理并批量测试

对每个 `scene_<id>/view_<id>` 中的一对 `JAX_Tile_*_RGB_*.tif` 和 `JAX_Tile_*_XYZ_*.tif`，使用下面的转换命令。场景和视图的十进制 ID 可以有前导零、缺号或乱序，输出保留原数值。例如 `scene_00917/view_0077` 生成 `scene_917/view_77/image_917_77.tif`、`height_917_77.tif` 和 `rpc_917_77.txt`。RGB 与 XYZ 按原始影像文件名配对，目录 ID 和文件名后缀可以不同。每个配对校验像素尺寸，直接提取 XYZ 第三波段的 WGS84 椭球高，使用原始三波段掩码和有限值判定有效区域，输出为单波段 float32 TIFF，NoData 为 NaN。RPC 从 RGB 的内嵌标签按原精度提取。

```bash
python -m scripts.prepare_full_frame_data \
  ./data/JAX_full_raw ./data/JAX_full_prepared \
  --rgb-mode symlink --workers 4 --resume
```

`--rgb-mode symlink` 使用指向原 RGB 的绝对软链接，保持原生像素和元数据并节省存储，需要原数据路径可用。需要独立复制数据时使用 `--rgb-mode copy`。`--resume` 按每个视图的原文件路径、大小、时间戳和输出清单验证并复用已完成的转换。每个视图完成后原子发布目录，最终写 `manifest.json`，记录原始 XYZ 对应关系和有效高程数量。

在单 GPU 上对整理后的全部场景顺序推理，模型只加载一次。每个场景的结果独立保存在 `scene_<id>`，整个测试的完成或失败状态以及各场景指标写入 `dataset_summary.json`。用 `--scene-id 917` 替换 `--all-scenes` 可以只测试一个指定场景。省略参考视图参数时每个场景自动选取实际可用的参考 ID。每次输入至少三张有足够重叠且边长不小于 512 的视图。如果个别场景失败，批量测试会记录原因并继续，最终返回非零状态。

```bash
CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=2 python -m scripts.infer_full_frame \
  --input ./data/JAX_full_prepared --all-scenes \
  --checkpoint ./weights/stage3_enu_ray_relative_normal_finetune_100ep/last.pt \
  --omega-weights ./weights/vggt_omega_1b_512.pt \
  --height-mode reference-p20 --evaluate --rpc-perturb-px 3 10 \
  --precision auto --batch-size 1 --overlap 0.25 --correction hybrid \
  --output ./work_dirs/jax_full_inference --resume
```

传入含高斯头的阶段四 checkpoint 时自动进行整景高斯融合和四个方向的 45° 低视角渲染。需要原生卫星视角渲染和相应影像指标时附加 `--render-satellites`，需要标准高斯 PLY 时附加 `--export-ply`。默认输出每视图的 Gaussian NPZ。V100 单卡使用 FP16，A100 和 RTX 4090 等支持 BF16 的卡使用 BF16。`--batch-size 1` 限制每次神经编码的窗口数。幅面和视图数量仍决定整景融合、投影的显存和主存需求。`--resume` 复用已完成的神经窗口预测并重新融合、评分。

本测试中的 `reference-p20` 以参考图的局部真值高程分位数作为高程先验。已有独立高程基准时使用 `--height-m` 或 `--height-dsm` 替代。`--evaluate` 默认以输入数据集的 RPC 为干净真值，先构建 tracks，再对输入相机加扰动。全幅 XY/XYZ 真值从干净 RPC 和椭球高反投影得到，原始 XYZ 的局部 X/Y 坐标系保存在原文件中，转换清单可用于后续独立配准评估。

### 单场景推理

已校准的样例可直接使用带内嵌 RPC 的原始卫星 TIFF，提供椭球高基准即可。以下 -22 m 仅适用于本例，生产时换成测区的先验值。

```bash
python -m scripts.infer_full_frame \
  --input data/test_total_frame --scene-id 72 \
  --checkpoint work_dirs/stage4_4090_512_full_100ep/last.pt \
  --reference-view 3 --height-m -22 --correction identity \
  --output work_dirs/scene72_native
```

本次五视评估使用已转换的 image、rpc 和 height 数据，允许自动筛选校正模型。

```bash
python -m scripts.infer_full_frame \
  --input data/test_total_frame_sat2world --scene-id 72 \
  --checkpoint work_dirs/stage4_4090_512_full_100ep/last.pt \
  --reference-view 3 --height-mode reference-p20 \
  --correction hybrid --evaluate --rpc-perturb-px 0 --export-ply \
  --output work_dirs/scene72_eval
```

- `--input` 指向包含 scene_72 或 scene_072 的根目录。每个 view_i 中放 image_72_i.tif 或名称含 _RGB_ 的卫星影像。优先取 rpc_72_i.txt，缺失时读 TIFF 的 RPC 标签。原始 XYZ 不参加推理。
- `--height-m`、`--height-dsm`、`--height-mode reference-p20` 三选一。DSM 必须有坐标系，第一波段为椭球高米值，按窗内 17×17 采样的 P20 细化两次。reference-p20 从转换后参考图的 height 真值模拟外部先验，不能当作无真值部署。另加 `--evaluate` 才使用各源图的 height 真值评分。
- 传入阶段三权重时仅生成几何，省去 `--export-ply`。阶段四自动输出整景高斯分片和渲染，`--export-ply` 额外生成标准 3DGS PLY。冻结 Ω 权重默认位于 weights/vggt_omega_1b_512.pt，程序核对其 SHA256 和 Ω 版本。
- 不给 `--reference-view` 时按合格位置比例、可用视图数、最低 IoU 选固定参考。默认 `--overlap 0.25`，边缘锚定，窗口均匀分布。`--source-views 4` 是每组上限，允许降到三视。默认每位置最多两种互补组合，最多 32 组补窗。用 `--groups-per-window`、`--max-supplements` 控制。输入和回写后的地面足迹均须满足 checkpoint 的 IoU 门槛。
- `--holdout 0` 从布窗、估计和融合前排除 view_0。其输入 RPC 用于渲染，启用测试扰动时该 RPC 也受到同样的采样协议，RGB 只作渲染对照。每折用独立输出目录。早期干净相机留一实验使用 `--holdout 0 --max-supplements 0 --correction identity --rpc-perturb-px 0`。
- 默认 `--batch-size 2` 只把相同视数的窗口组一起编码。默认 `--render-tile 512` 控制目标画布分块，虚拟视图边长 `--low-side 8192`，四个方位均直接按 8192×8192 光栅化，分块结果汇集到 CPU 画布以控制显存。可以显式设定其他正整数分辨率。添加 `--render-satellites` 可额外生成原生卫星视角及 PSNR、SSIM 等指标。默认 DSM 网格 `--dsm-resolution 0.5`，单位为米。
- `--encode-only` 到神经网络输出为止。中断后在原命令加 `--resume`，若之前仅编码，去掉 `--encode-only`。程序校验文件路径、大小和修改时间、RPC 文本、精度与布窗签名，重用已原子写入的窗口预测。校正、融合、渲染重新计算。独立实验请使用不同输出目录。
- 目前需要 CUDA。窗口编码和投影分批执行，主存保留各视图完整栅格，显存保留合并后的高斯和当前相机投影。降低 render-tile 只能减少部分峰值。在更大幅面上应预估主存、显存和磁盘，不能据 2048 样例推断可容纳任意幅面。整景 RPC 拟合不通过会停止，避免用未验证的近似投影。

## 2. 训练方式

```bash
python -m scripts.stage4_3dgs \
  --config default_configs/enu_stage4_3dgs_512_full_4090.yaml \
  --data-root data/test_total_frame_sat2world --all-scenes --crops-per-scene 2 \
  --init-from work_dirs/stage4_4090_512_full_100ep/last.pt \
  --affine-sampling full-frame --guided-crops --gpu-render-coverage \
  --epochs 1 --workers 0 --work-dir work_dirs/scene72_joint_smoke
```

该命令用于检验管线。正式训练换成训练集和独立输出目录，测试场景不要混入训练集。需要让几何学习新扰动时使用联合训练，避免添加 `--gaussian-head-only`。启用 rpc_refit 的新训练默认使用 full-frame。旧采样可用 `--affine-sampling legacy`。阶段一至三走 scripts.phase1_match，阶段四走 scripts.stage4_3dgs。精确续训沿用已有策略，没有此字段的旧检查点沿用 legacy。改变策略请用新目录和 `--init-from`。测试及验证集保持原协议。

每次取训练样本按种子、游标和观测编号抽取，首视图恒为单位阵。其余每视独立在整幅图上定义 D。平移取随机方向，线性部分使用随机 2×2 矩阵，按从图心到四角的最大位移归一。下表各范围单位均为像素。

|类别|抽样概率|图心平移模长|线性项最大角点位移|
|---|---:|---:|---:|
|无扰动|10%|0|0|
|小扰动|20%|0–3|0–1|
|平移为主|50%|3–8|0–2|
|混合仿射|15%|2–6|1–4|
|较强线性项|5%|1–4|3–6|

D 的角点总位移不超过 10 px，逆矩阵受模型输出范围约束，本次为 11 px。原图坐标按行、列排列。若 D(p)=Lp+t，窗原点为 o，则局部扰动为 Lp+t+(L−I)o，训练标签取其逆。RGB 仅作整数裁切，使用扰动后的映射重拟合局部 ENU RPC，重建两种尺度的射线。全幅矩阵仅存元数据，不传给模型。不同样本仍独立抽样，同一场景跨 step 不固定一套矩阵。旧 3–10 px 下限只在 legacy 中保留。对 2048 方图随机抽样 5000 次，约 32.86% 的局部窗最大位移低于 3 px，中位数为 4.22 px。混合比例是本次设计选择，尚未用传感器误差统计标定。

## 3. 输出和判读

- run.json 记录场景 ENU 原点、整景 RPC 拟合误差、布窗方案和缓存签名。coverage_i.png 为布窗计数，最终覆盖以 geometry/view_i/support.tif 为准。windows.jsonl 记录每组的来源、局部校正及排除原因。
- calibration.json 记录原 RPC 引用、候选矩阵、最终 applied、inverse、9×9 位移场。像方正向顺序为原 RPC 投影后左乘 applied。单位阵模式 identity 和只估计不应用的 estimate 都保留原相机。translation 只求平移，center、grid、hybrid 分别使用中心点、5×5 网格、中心加权网格。重复位置权重归一，Huber 迭代估计。独立位置不足 6、跨度或象限不足、条件数过大时降级为平移。
- `--evaluate` 时，`--correction auto` 默认直接应用模型的 hybrid 全幅拟合，以便评价模型自身预测能力，避免独立光学验收门槛将预测全部回退为单位阵。显式 `--correction hybrid` 等价。无 `--evaluate` 时的 auto 以及显式 `--correction verified` 使用独立 SIFT 三视轨迹，两视交会后预测剩余一视。至少 24 条有效观测、覆盖 4 个空间格，中位数至少改善 0.2 px 且改善 10%，P90 恶化不超过 0.1 px，再做多相机联合复核。证据不足或联合复核失败会保留输入相机。参考相机和留出相机始终保留输入投影。`calibration.json` 记录实际矩阵、最大应用位移和回退原因；报告列出有效校正视图数量，`identity_only` 表示没有实际应用非单位矩阵。旧有推理可用原扰动参数和 `--resume --correction hybrid` 复用模型窗口缓存，重新拟合并评估。
- 统一校正回写到各自的窗坐标，复用解码的 Up 与 XY 偏移做一次反投影，经 ECEF 转至场景 ENU。融合以窗内权重最大的有效点作锚，偏差大于等于 2 m 的点权重为零。跨视支持要求往返误差不超过 3 px、空间距离不超过 2 m。潜在遮挡单独处理。高斯按同源像素去重，旋转四元数，按局部视图密度补偿光学厚度。
- geometry/view_i 下有椭球高、场景 ENU 点图和支持栅格。support.tif 六个波段为有效标记、融合贡献数、跨视支持数、冲突数、相对锚点的加权 RMS 距离及自身回投误差。geometry 下有场景 ENU 彩色点云和 UTM DSM，DSM 取有跨视支持且支持票不低于冲突票的点中各网格最高高程，同时输出计数。高程单位均为米，未覆盖区域为 NoData。
- 全场景合并各视图的有效预测像素，使用 1%–99% 分位数构建深蓝、青色、绿色、黄色的统一色阶，记录为 `geometry.json` 中的 `scene.height_color_range_m` 和 `scene.height_color_percentiles`。`geometry/view_i/height.png` 为预测图，评估时额外生成 `height_truth.png`，二者使用相同色阶，超出范围的预测或真值映射至端点，无效像素为黑色。`geometry/dsm.png` 也采用此色阶，原始数值高程与误差计算保持原有精度。
- `geometry/blocks/block_000000/view_i/` 保存各推理块整景融合前的原生 512×512 高程预测图和 `--evaluate` 时对应原图窗口的真值图。每组块合并其多视有效预测像素计算独立 P1–P99 色阶，组内预测及真值共享此范围。`metadata.json` 记录逐视原图行列窗口与色阶，`geometry/blocks/index.json` 汇总全部推理块。未通过校正后足迹检查但已完成神经编码的块也导出其重建高程，标明未参与融合。编码前失败的块在索引记录原因。
- `geometry/blocks/overviews/view_<id>_blocks.png` 为该视图原图上的实际窗口范围和六位块编号，例如 `000017` 对应 `geometry/blocks/block_000017/`。同一视图的完全相同窗口合并标注所有编号，彩色框与编号背景边框对应；R 表示未参与融合，X 表示未完成编码。标签避让重叠，极密集的视图自动生成额外的分页定位图，全部路径记录在 `index.json` 的 `overview_images` 字段及整景报告中。
- 对已经完成逐块高程导出的测试，在仓库根目录运行 `python -m scripts.plot_full_frame_blocks --inference-dir ./work_dirs/scene_072_test ./work_dirs/scene_079_test` 即可补生成定位图。也可传入 `--all-scenes` 推理的根输出目录，脚本会处理其中各 `scene_<id>` 子目录。若输入数据移动过，附加 `--input` 指向新数据根目录。
- gaussians/view_i.npz 保存 14 列属性和源像素，定义见 format.json。renders 默认仅保留相对水平面 45° 的四个方位（0°、90°、180°、270°），每张图同时输出 alpha、场景 Up 和排序深度。恢复旧推理目录时，在新渲染成功后清理旧策略生成的 20°、俯视和未请求的卫星渲染文件。`--render-satellites` 额外保留每个原生卫星视角，卫星深度为全局最高 Up 加 1 再减当前 Up，针孔深度为相机 z。卫星指标在真实目标图的有效像素上计算，未覆盖区域计入误差。
- report.md 供浏览，summary.json、geometry.json 和 calibration.json 供数值分析。XY 与 XYZ 真值由原始 RPC 和 height 反算，无法独立检验原 RPC 的绝对定位精度。

### 几何校正的多视 tracks 评估

更新后的阶段四真实数据验收在 ASCII 模式（`LC_ALL=C PYTHONCOERCECLOCALE=0 PYTHONUTF8=0`）下完成，包含五视 2048×2048 原图、32 组窗口、150 条真值 tracks 和 692 个共同有效像点。注入 3–6 px 扰动后，旧光学验收方法因逐视拒绝及联合复核回退而保留全部输入 RPC，平均误差维持 3.2284 px。直接使用同一模型窗口的 hybrid 拟合时，对四个非参考视图应用校正，平均重投影误差降至 1.5829 px。预测与真值高度图共同使用 −22.973 至 −2.631 m 色阶，五张卫星和九张虚拟视图均成功渲染。该单景实验验证了流程的正确性，模型的全测试集精度仍应独立统计。

输入测试数据的 RPC 为真值 RPC。`--evaluate` 默认先在干净 RPC 和 height 上生成并保存固定真值 tracks，随后独立扰动全部视图的 RPC，最后把扰动相机用于布窗、局部 RPC 拟合、raymap、模型预测和整景校正。影像、height 和输入 RPC 文件均保持原样。评估使用 CPU 双精度进行校正前后前方交会，真值 tracks 不参与模型推理和校正候选选择。

`--rpc-perturb-px 5` 指定每张图四角最大位移为 5 px，`--rpc-perturb-px 3 10` 从区间内独立抽取最大位移。`--evaluate` 默认使用 3–10 px，`--rpc-perturb-px 0` 对应干净相机对照。`--rpc-perturb-mode` 支持 `mixed`（默认，继承训练扰动形状）、`translation`（平移）、`affine`（旋转、缩放、剪切和平移组成的仿射）。`--rpc-perturb-seed` 默认 20261219，与场景 ID、视图 ID 共同决定采样，支持重现实验。每景的 `rpc_perturbation.json` 记录实际注入矩阵、逆矩阵、最大像素位移和前后 RPC 指纹，`perturbed_rpcs/` 单独保存派生相机，`--resume` 验证原参数后继续使用相同相机。

默认全部视图包括参考视图均施加扰动。当前模型以参考相机为固定基准，其绝对位置误差可能保留在重建中，tracks 反映各相机的相对几何一致性。加 `--keep-reference-clean` 时，先确定参考视图并保留其真值 RPC，其余视图进行扰动，和训练时的参考规范一致。

默认目标为 300 条空间均匀分布、至少三视可见的 tracks。对于每张源图，在规则像素格网上从真值 height 和真值 RPC 反算物点，正向投影至其余视图，用图像有效掩码、双线性高程支持、局部高程起伏和目标高程一致性检查可见性。随后在公共 ENU 平面做最远点采样，去除距离不足 1 m 的重复点，优先保证各视图都存在观测。`--track-count` 必须大于 100，`--track-min-views` 默认 3，`--track-height-tolerance` 和 `--track-surface-relief` 分别默认为 3 m 和 6 m。几何条件不足导致共同成功的 tracks 不超过 100，或者有视图缺少共同有效观测时，报告会明确给出不完整状态。

记真值 RPC 的精确正向投影为 \(f_i(X)\)，注入的全幅扰动为 \(D_i\)，固定真值像点为 \(p_{it}=f_i(X_t^{GT})\)。扰动 RPC 的投影为 \(D_i f_i(X)\)。校正前令 \(A_i=I\)，校正后使用 `calibration.json` 中实际应用的 `applied` 矩阵。分别求解

\[
\hat X_t = \arg\min_{X\in\mathbb{R}^3}\sum_{i\in V_t}\left\|A_i D_i f_i(X)-p_{it}\right\|_2^2.
\]

参数 \(X=(E,N,U)\) 是场景 ENU 米制坐标，计算时转为大地坐标并直接调用原始 RPC。该方式避免局部或全幅 ENU RPC 拟合近似影响亚像素评估。初始物点通过输入 RPC 的共同高度偏置和各观测射线求得，三个物方坐标均自由优化。每条 track 独立使用双精度 Levenberg–Marquardt，0.1 m 中心差分雅可比、最多 40 次迭代，检查投影有效性、奇异值比和收敛状态。所有满足可见性条件的像点都参加普通最小二乘。校正前后统一使用共同求解成功的 tracks 统计，不按残差大小截断。

最终对每个观测保存 \(d_{it}=A_i D_i f_i(\hat X_t)-p_{it}\) 的行、列有符号分量以及 \(e_{it}=\|d_{it}\|_2\)。`calibration_tracks` 目录包括 `truth_tracks.npz`（扰动前固定构建的真值观测）、`observations.csv`（每条 track 和每张可见视图的坐标及误差）、`tracks.csv`（物方坐标、交会状态及每条 track 的统计）、`views.csv`（每视图统计）、`track_view_errors_px.csv`（按 track 和视图展开的前后误差矩阵）和 `summary.json`（全部共同有效观测的 MAE、中位数、RMSE、P90、P95、最大值和支持量）。不可见或无法交会的记录保留空项和状态。`view_<id>_corrected.png` 的粗箭头从真值像点朝重投影方向绘制，非零向量显示长度至少为箭杆宽度四倍。额外 `view_<id>_corrected_x20.png` 和 `view_<id>_before_x20.png` 默认先放大位移二十倍，再应用箭杆宽度六倍的最小长度，倍率由 `--track-arrow-scale` 控制。以 2048×2048 图像为例，放大图的非零箭头最短为 36 个显示像素。原始误差小于 1 px 为绿色，1–3 px 为黄色，大于 3 px 为红色。右下角图例标明当前倍率、颜色含义、零误差与无交会标记、实际残差比例尺及最小显示长度。例如 20 倍时标为 5 px 的比例尺对应 100 个图像像素。短箭头受最小长度约束，精确误差以表格为准。逐点数字标签保持关闭。全数据集的 `dataset_track_summary.json` 合并各场景的实际共同观测重新计算分位数。

在干净相机对照组 `--rpc-perturb-px 0` 中，校正前残差理论上接近零。对于历史上已经在外部施加扰动的数据，使用 `--rpc-perturb-px 0 --track-truth-root` 指向保留相同像素网格和视图 ID 的干净数据集。所有相机共有的绝对定位偏差可能由自由物方交会吸收，因此重投影残差衡量的是像方相容性，绝对精度还需要独立控制点。

已有整景推理结果可以直接读取 `run.json` 和 `calibration.json`，在 CPU 重新生成上述评估，无需运行神经网络或渲染。

```bash
python -m scripts.evaluate_full_frame_tracks \
  --input ./data/JAX_full_prepared \
  --inference-dir ./work_dirs/jax_full_inference --all-scenes \
  --track-count 300 --track-min-views 3 --track-arrow-scale 20
```

单个场景用 `--scene-id 917` 替换 `--all-scenes`。对集成扰动的测试，`--input` 始终指向原干净数据集。复评自动从本次输出读取已保存的派生 RPC 和固定 truth tracks，不需要重新加扰动或重新运行模型。该命令中的 track 数量参数用于旧版没有保存控制集的结果，集成测试优先使用已保存的控制集及原采样条件。

集成扰动的实际验收使用五视 2048×2048 样例、阶段三 U3000 权重、FP16、`--rpc-perturb-px 3 8 --rpc-perturb-seed 20261219`。五视均成功按规定幅度扰动，包括参考视图。300 条真值 tracks 在扰动前生成并保存，1394 个有效像点全部完成交会。模型校正的 MAE 从 3.9681 px 降至 1.9538 px。使用清单中已知正确逆仿射则降至 0.000242 px。独立 CPU 复评的真值观测和所有整体统计与首次评估逐项完全一致，原始五个 RPC 的 SHA256 均保持一致。

本机五视 2048×2048 样例的 300 条 tracks 共有 1394 个可见像点，全部通过双精度交会。以四个非参考视图各自约 3–6 px 的已知全幅仿射扰动构造输入，使用同一批独立干净 RPC 真值 tracks，得到以下结果。模型为高程结构微调后的阶段三 U3000，校正模式为 auto。已知逆仿射使用完全相同的观测表，用于检验评估的变换方向和求解正确性。

| 策略 | MAE (px) | 中位数 (px) | P95 (px) |
| --- | ---: | ---: | ---: |
| 扰动输入 | 3.6624 | 3.7939 | 5.1608 |
| 模型校正后 | 1.8514 | 1.9441 | 3.2801 |
| 已知正确逆仿射 | 0.000242 | 0.000155 | 0.000686 |

在无人工扰动的同源 RPC 上，模型校正后误差由 0.000242 px 变化至 0.4323 px。该样例说明独立真值与同源 RPC 评估的不同判读条件，不能据单场景推断全测试集的校正精度。

## 4. 本机验收

逐块高程与无数字箭头更新在相同真实五视样例上复用了 32 组阶段四窗口缓存，完整生成 128 张预测和 128 张真值块图，尺寸均为 512×512。32 组独立 P1/P99 色阶均不同，独立读取真值源图的 128 个窗口并按记录色阶重新着色，逐像素与导出图一致。全景 19,837,645 个有效预测像素的 P1/P99 为 −22.280492 m 和 −7.835077 m。数值高程 TIFF、逐视几何指标和 tracks 误差统计与之前完全一致。四张 8192×8192 45° 渲染全部成功，缓存复用及重新融合、输出、渲染耗时 164.4 s。2048 像素真值图的彩色箭杆宽 6 px，非零残差最小显示长度为 24 px，亚像素残差方向可辨识。

上一轮 8K 可视化验收使用阶段四 U600、五张 2048×2048 图像、32 组窗口和 19,759,258 个高斯。在 RTX 4090 D 上完成全流程耗时 170.2 s，峰值 CUDA 分配约 6384 MiB。四个 45° 方位的 RGB、alpha 和 Up/depth 均为 8192×8192，渲染目录只有这四个方位。150 条 tracks 的校正前后 MAE 分别为 3.2284 和 1.5829 px。

本次用原阶段四 work_dirs/stage4_4090_512_full_100ep/last.pt 测试推理。另用阶段三 weights/stage3_enu_ray_relative_normal_finetune_100ep/last.pt 直接读取原始内嵌 RPC，给定 h = −22 m，自选参考 3，50 组均完成。阶段三、四的训练短测各完成两次更新，阶段三在第一步后退出再从游标 1 恢复到第二步，阶段四重新启动后恢复到已完成的游标 2。短测只验证训练链路，尚未证明重新训练后的泛化收益。

五视样例每张图 2048×2048。固定参考 3，25 个规则位置，50 组基础窗，32 组补窗，使用 reference-p20。auto 分支一组补窗校正后的 IoU 为 0.799397，已剔除。保留组最低 IoU 在校正前后分别为 0.80057 和 0.80043。五视有效覆盖率依次为 90.01%、99.07%、91.39%、100%、99.31%。以下按各自有效像素加权汇总，两组有效掩码略有不同。

|整景策略|融合组|高程 MAE|XY 平均距离|XYZ 平均距离|高斯数|
|---|---:|---:|---:|---:|---:|
|identity|82|1.442 m|0.380 m|1.498 m|20,062,477|
|auto|81|1.441 m|0.436 m|1.532 m|20,052,074|

原始数据上 auto 选择 view_0 平移和 view_4 中心拟合，另外三视保留单位阵。独立轨迹中位残差分别从 1.56、3.16 降到 1.26、2.02 px，但按原 RPC 生成的 XY 误差上升。若已确认原 RPC 是校准基准，优先使用 identity。auto 生成 12,539,342 个体素点、5 张原生卫星视图和 9 张虚拟视图，含 PLY 的缓存重放耗时 163 s，CUDA 峰值分配 6781 MiB。原生相机回渲染 PSNR 为 15.74–22.78 dB。独立留出 view_0 后使用另外四视重建，目标覆盖 89.80%，PSNR 14.77 dB，SSIM 0.5401。该分数包含未覆盖的边缘，视角间色差、树冠与立面欠清晰仍是限制。

另一次对四张非参考整图注入已知扰动，重新规划 50 组窗口。view_0 包含剪切和缩放，其他三视为平移。按 41×41 原图格网计算校正后相对于注入前的误差。单位阵平均 5.768 px，自动选择 1.889 px，P95 为 3.499 px，中心、网格、混合六参分别为 1.896、1.902、1.897 px。自动选择在此例保留四个平移候选。view_4 仍残留 3.50 px。单例无法证明某种估计器普遍最优。使用以下命令复现实验。

```bash
SAT2WORLD_FULL_FRAME_CHECKPOINT=work_dirs/stage4_4090_512_full_100ep/last.pt \
  python -m pytest -q -s tests/test_enu_full_frame.py tests/test_enu_full_frame_checkpoint.py
```

方案中的更广泛研究项仍需单独验证，包括多场景、多种子、弱非仿射偏差、逐视留一、不同重叠率和独立测量控制点。当前固定参考策略不会对缺少共同参考的区域强行换基准。现有实现对重叠区域使用稳健锚点融合，未做完整的多峰曲面聚类。低视角只能渲染卫星输入提供的表面信息。
