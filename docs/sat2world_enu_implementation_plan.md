# Sat2World 全 ENU 几何与多视匹配实现方案

同一场景共享一个 ENU 米制坐标系。先为场景内的每张影像拟合 ENU RPC，再用它生成 raymap 和恢复三维。相机头预测像方仿射，正投影时将仿射接在 ENU RPC 的像素输出端。阶段一训练多视匹配与五个 Ω 跨视 block 的 LoRA。阶段二加入像方仿射、高程和稠密点头，以共享 ENU 中的米制残差约束几何。[原实施规格](sat2world_implementation_spec.md) [阶段一既有结果](phase1_matching_4090.md)

| 决策 | 新路线 |
|---|---|
| 场景几何 | 先固定场景 ENU，再逐张整图拟合 ENU RPC。裁块只组合像素平移 |
| 几何输入 | 每层 raymap 保留 `(E,N,U)/200` 三维。删除七维场景条件、跨视投影折线及粗匹配中的折线偏置 |
| 相机 token | 在每个视图内对 raymap 做空间分区汇聚，把几何特征作为预训练相机 token 的残差 |
| 多视匹配 | 一次编码同场景多视影像，共享匹配头输出所有有向视图对 |
| Ω 适配 | 阶段一在五个特殊 token 跨视 block 的 QKV 和输出投影加 rank-8 LoRA |
| 后续校正与恢复 | 相机估计六参数像方仿射，高程估计 Up，稠密预测与真值使用共享 ENU 米制三维坐标 |

## 1. 场景 ENU 的确定

1. 优先用训练与部署都可获取的 AOI 锚点。缺省从定序参考影像的固定锚像素及其有效 `HEIGHT_OFF` 建立原点。在选裁块和注入训练扰动前锁定参考视图、原点及垂直基准。所有视图、扰动副本、重叠裁块与重载复用同一场景框架。
2. 由原点经纬度和椭球高得到 ECEF 原点 $c$ 及 ECEF 到 ENU 的旋转 $R$。正向变换为 $X_{\mathrm{ENU}}=R(X_{\mathrm{ECEF}}-c)$，逆向为 $X_{\mathrm{ECEF}}=R^\top X_{\mathrm{ENU}}+c$。ENU 轴顺序固定为 East、North、Up，单位米。保存椭球、原点、旋转、源垂直基准和版本。跨场景合并经各自的 ECEF 变换重表达。用 PROJ 对照原点、场景边缘和跨框架往返。[PROJ 站心转换](https://proj.org/en/stable/operations/conversions/topocentric.html)
3. 原始 RPC、高程 TIFF 与点云先核对垂直基准。正高按确认的地球重力模型转为椭球高，再连同经纬度逐点转为 ENU。**固定 $U$ 对应一个局部平面。** 椭球高与 ENU 的 Up 通过三维坐标变换联系。JAX 冒烟可沿用明确记录的椭球高假设，绝对高程验收使用基准已确认的样本。原始经纬高留在几何预处理和地理坐标输出的边界，原点元数据用于几何计算和结果追溯。

项目物方接口保存米制坐标。网络 raymap 固定除以 200。每张影像的 ENU RPC 另有数值拟合所用的中心和尺度。三种尺度各自记录。AOI 划分按地理区域进行，同一场景的相邻裁块和所有扰动副本放在同一集合。

## 2. 每张影像的 ENU RPC

### 2.1 投影接口与支持域

使用三次有理多项式 $P_i^0(E,N,U)\mapsto(r,c)$。行和列各有 20 项分子和 20 项分母，分母常数固定为 1，正向共有 78 个自由系数。保存物方和像方归一化量、单项式顺序、有效域、误差报告和坐标系标识。每个场景内每张整图拟合一份，裁块通过记录的整图到裁块变换 $S_i$ 生成 $S_i P_i^0(X)$。拟合覆盖 AOI 实际使用的整图范围和高度。整幅有效范围超过单个有理函数的精度预算时，按地理子域拟合，子模型共享同一 ENU 原点。米制 RPC 使用自己的格式标识和单位。 [Tao 与 Hu 的地形无关 RPC 拟合](https://www.asprs.org/wp-content/uploads/pers/2001journal/december/2001_dec_1347-1357.pdf) [NASA Ames Stereo Pipeline 的体积采样](https://stereopipeline.readthedocs.io/en/stable/tools/cam2rpc.html)

新增 ENU 帧和 ENU RPC 的独立接口，提供 `project(X)`、`unproject_at_up(pixel,U)` 及有效域状态。复用现有原始 RPC 的读写和双精度投影。拟合调用原始 RPC 的最终有效投影，保留已有像方调整的作用方向。 [原始 RPC 实现](../geometry/rpc.py) [现有双精度几何工具](../geometry/phase1_geometry.py)

### 2.2 用像素与固定 Up 构造拟合控制点

1. **确定物方高度范围。** 从训练地形、屋顶和边界的 ENU 高程覆盖校准，给拟合体积留余量。首轮可用当前 JAX 样例试验七层 raymap 的 $[-90,90]$ m。RPC 拟合体积覆盖七层并可更宽。部署从已保存的协议配置获得物理区间，训练高程真值只用于校准和验收。
2. **为像素设置密集 Up 层。** 对受控的 $(r,c,U_k)$，在固定 $U_k$ 下求对应 $E,N$。以原始 RPC 近似逆为初值。每次将 $(E,N,U_k)$ 从 ENU 变回经纬高并通过原始 RPC 投影，用双精度阻尼 Newton 消除行列误差。另一种实现是沿该像素的原始定高反投影求解 $U(h)=U_k$，再核验源相机回投。由此得到每层的米制 3D 控制点和对应原图像素。
3. **设定密度与验证集。** 首轮可试 $33×33$ 像素控制位置和 21–41 层 Up，强制覆盖四角、边缘、内部和高度边界。在像素网格中点、层间及边缘极值带留出独立验证点。可补充规则 ENU 切片中能投到影像的物方点，填补斜视带来的覆盖不均。逐像素密集网格作为指定 ROI 的压力验收。512×512×41 约 1075 万点每视图，按行块生成并流式统计。训练端读取系数和 raymap 缓存。
4. **拟合正向与逆的初值。** 对归一化控制点，用带正则的 QR 或 SVD 解线性初值，再按需优化真实像素投影误差。限制高阶项并检查分母裕量、水平投影 Jacobian 条件数和覆盖。可另拟合 $(r,c,U)\mapsto(E,N)$ 作为逆的初值，使用时对同一个正向模型少量精化并复核回投。这样 raymap、相机修正和点图反投影可用同一正向定义。
5. **验收与缓存。** 记录留出集的正向像素误差、固定 Up 水平米制误差、反投影往返、分母异常和失败掩码。正向 p95 0.05 px、p99 0.10 px、域内最大 0.25 px 可作为首轮候选阈值，按实际边界和训练精度预算校准。加密控制点后仍失败的模型缩小支持域重拟合，或标记视图不可用。缓存键绑定原 RPC 校验值、ENU 原点、影像和像素约定、拟合体积、采样与代码版本。拟合误差以原 RPC 为比较对象，绝对几何误差使用独立控制点。

基准和初始投影用不同接口语义。真实输入直接对收到的初始相机做 ENU 拟合。对合成监督组，先拟合未扰动的基准相机，再在同一个像素坐标系中显式组合合成仿射，构造零至 5 px 的初始投影。一个基准拟合可供多个扰动样本复用。固定裁块 RGB 和真值标签随所有扰动副本共用，输入 raymap 按扰动相机重算。保存父相机标识、仿射、裁块变换和实际像移。预处理与度量几何用 float64，归一化后供网络读取的 raymap 用 float32。[合成扰动与校正方向](#62-像方仿射的定义与合成扰动)

## 3. Raymap 与相机 token

输入为 `images[B,V,3,512,512]`、有效像素和 patch 掩码，以及 `raymap[B,V,32,32,7,3]`。patch 中心沿用 $(16i+7.5,16j+7.5)$。全部视图在共享 ENU 中用同样七个固定 Up 层，按从低到高写入 $(E,N,U)/200$。布尔有效性只作为采样和汇聚掩码，几何 MLP 输入保留三个坐标通道。失效层填零并记录。有效几何不足时跳过该视图或样本。删除旧场景编码器、折线生成与折线距离偏置。[现有 raymap 构造](../geometry/phase1_geometry.py) [现有输入字段](../dataset/phase1_dataset.py)

### 3.1 用有序空间分区生成相机残差

1. 七层有序三维点展平为 21 维，用 `Linear(21,128) → GELU` 生成共享中间特征。逐 patch 用 `Linear(128,1024)` 生成残差，加到 Ω 的 RGB patch token。
2. 每视图的 32×32 网格划成 **4×4 个区域**。每区对几何可靠的 patch 做掩码平均，得到 16 个 128 维向量。按行优先拼成 2048 维，再用 `Linear(2048,256) → GELU → Linear(256,1024)` 得到该视图的相机残差。
3. 两个残差头的末层采取小权重初始化，标准差起跑可用 $10^{-4}$，bias 初始为 0。相机残差加到该视图的预训练相机 token，原有寄存器顺序沿用 Ω。空区域贡献零，整视图无可用几何时相机残差置零。

分区汇聚保留影像中心与边缘的视线分布，以及不同视角下的方向变化。七层有序点统一编码，MLP 可以读取层间位移。整图均值容易丢失空间分布。规则分区的形状固定，在双视和多视下参数相同，便于先与「只注入 patch」和「加全图均值相机残差」做等预算对照。首轮用同场景不同斜视影像检查相机残差是否产生视图差异，再确认损失分别到达两个几何分支。[现有 Ω 残差注入位置](../model/phase1_matcher.py)

```mermaid
flowchart LR
    RPC["共享 ENU 和逐视图 ENU RPC"] --> Ray["七层 ENU raymap"]
    Ray --> G["共享逐 patch 几何编码"]
    G --> P["patch 残差"]
    G --> C["分区汇聚生成相机残差"]
    RGB["同场景多视 RGB"] --> V["Ω 的 RGB patch 编码"]
    V --> A["多视交替注意力"]
    P --> A
    C --> A
    A --> M["共享粗匹配"]
    RGB --> L["浅层 RGB 特征"]
    M --> F["局部细化与置信度"]
    L --> F
    F --> O["所有有向视图对匹配"]
```

## 4. 一次多视编码和两两匹配

输入同一场景的 $V\ge2$ 个视图，一次 Ω 前向得到全部视图的描述符与浅层特征。共用一套粗匹配、细化及置信头，遍历 $V(V-1)$ 个有向视图对。三视输出 6 个方向，四视输出 12 个方向。输出通过稳定的源视图 ID、目标视图 ID 和源 patch 索引标定，包含候选目标像素、粗分、置信度和接受状态。低重叠或无重叠的视图仍有对应的输出项，允许返回空匹配。

当前阶段一已具备有向边循环，数据入口显式接受双视或三视，并跑过三视容量检查。新版扩展到可配置的多视。样本选择利用 ENU RPC 估计各视图覆盖，按边保存重叠和连通性，允许部分视图对低重叠。边的覆盖用于数据组织与评价。模型评分由视觉特征和注入的 ENU raymap 共同决定。 [已有有向数据接口](../dataset/phase1_dataset.py) [现有匹配损失](../loss/phase1_objective.py)

粗匹配仍在目标有效 patch 上全局评分，保留无匹配类与空间去重 top-4。训练起跑可维持每边 128 个源查询、每块 32 个，避免同时存放全部边的大型分数矩阵。按场景对有监督的边与查询做归一化，避免更多视图隐式加大场景权重。验证评估全部有效源查询，分别统计可见、已知无匹配和未知数量。后续按像素做双向一致性与三视成环检查，为轨迹组装提供依据。

标签来源可以是独立三维点，也可离线用源高程 TIFF 和基准 RPC 构造。先把物方点转成共享 ENU，再投影得到配对真值像素。检查目标有效域、表面一致性与边界。保留现有粗分类、细化、热图和置信损失，局部真值引导窗口仍只用于训练。按粗召回、候选窗口可达率和四个细化候选中的最优坐标误差定位瓶颈。 [当前可见性标签](../loss/phase1_labels.py) [既有验证指标与结果](phase1_matching_4090.md)

## 5. 五个特殊 token 跨视 block 的 LoRA

阶段一在 Ω 1B 的零基 `inter_frame_blocks[2,6,9,14,20]` 中加入 LoRA。这五次跨视步骤只处理每视图一个相机 token 和 16 个寄存器 token。每个视图的 raymap 先更新本视图的相机 token，不同视图再通过这些 block 交换信息。更新后的特殊 token 经后续视图内 block 传给 patch。沿用官方的 24 组注意力调度与特殊 token 排列。 [VGGT-Ω 论文](https://arxiv.org/abs/2605.15195) [官方聚合器](https://github.com/facebookresearch/vggt-omega/blob/main/vggt_omega/models/aggregator.py)

### 5.1 适配范围与参数

| 项目 | 阶段一起跑配置 |
|---|---|
| LoRA 位置 | 五个目标 block 的融合 `attn.qkv` 和 `attn.proj`。在原线性输出上叠加低秩残差，保留融合 QKV 的 K bias 屏蔽 |
| 秩与初始化 | `rank=8`、`alpha=16`、`dropout=0`。低秩分支用随机 A 和全零 B，初始增量为零 |
| 可训练参数 | 10 个投影适配器共 245,760 个参数，外加共享几何编码、两个几何残差头、粗细匹配与置信头 |
| 学习率 | LoRA 组先用 `1e-4`、几何组 `1e-4`、匹配头组 `2e-4`，按实际更新 warmup 和衰减 |
| 权重与反传 | Ω 原始参数保持冻结。仅 RGB patch embed 可以放在 `no_grad` 下。残差注入后保留梯度通向 LoRA 和新几何分支 |

LoRA 的零增量初始化便于直接核对与官方 Ω 的一致性。Touvron 等关于 ViT 注意力适配的结果支持先从注意力投影入手。ExPLoRA 的遥感结果来自自监督继续预训练和下游任务，提供了参数高效域适配的经验。阶段一以本项目在地理留出数据上的匹配指标验收适配效果。 [Hu 等，LoRA](https://arxiv.org/abs/2106.09685) [Touvron 等，ViT 注意力微调](https://www.ecva.net/papers/eccv_2022/papers_ECCV/papers/136840490.pdf) [Khanna 等，ExPLoRA](https://proceedings.mlr.press/v267/khanna25a.html)

### 5.2 训练和检查点

1. 关闭几何残差并将适配器置于零增量，核对官方 Ω 的输出等价。启用几何和 LoRA 后做连续真实更新，检查五层的低秩分支和两个几何残差头有梯度。B 从全零开始，首次更新可先观察 B，随后检查 A 的梯度与更新。
2. 单卡主线按双视、三视、四视逐档测量实际显存和更新耗时。按地理留出、视图数、零／轻扰动记录 Recall@4、候选窗口覆盖、1／2 px 准确率、相同覆盖下的误差及无匹配拒绝率。相同新架构下可关闭 LoRA 做冻结基线，对照中沿用几何编码、相机汇聚和匹配头。若候选已覆盖真值而细化指标仍低，先用候选内最优误差定位细化分支。
3. 更新阶段一的保存逻辑。当前 `trainable_state` 会排除所有 `omega.*`，新版按允许的参数名显式保存指定五层的 LoRA 张量，并与基础 Ω 权重哈希、层索引、rank、alpha 绑定。保存几何和匹配头、优化器、调度器、随机状态及数据配置。重载时严格核对预期键和形状，验证指标与固定样本预测应可复现。[当前权重保存入口](../model/phase1_matcher.py)

## 6. 像方仿射校正与 ENU 三维恢复

### 6.1 ENU 重参数化下的像方校正

设 $G$ 为 ENU 到原 RPC 地理坐标的变换，$P_i^{geo}$ 为原始整图投影，$P_i^{ex}=P_i^{geo}\circ G$ 为对同一摄像模型的精确 ENU 表达。设 $A_i^{full}$ 为整图像素坐标中的校正，则

$$
(A_i^{full}\circ P_i^{geo})\circ G
=A_i^{full}\circ(P_i^{geo}\circ G)
=A_i^{full}\circ P_i^{ex}.
$$

因此物方坐标变换前后使用同一个像方矩阵。离线拟合得到的 $\widehat P_i$ 在数值上近似 $P_i^{ex}$。若其某点的像素残差为 $\epsilon_i$，使用同一个仿射后，相对精确投影的残差为 $L_i\epsilon_i$，其中 $L_i$ 为 $A_i^{full}$ 的线性部分。实现中将校正矩阵和 ENU RPC 明确组合，拟合残差单独验收。独立重拟合两套三阶模型可能产生不同的残差，尤其是行列剪切会组合两个有不同分母的有理函数。运行时和导出都用「基础 ENU RPC + 像方仿射」保存有效相机。

### 6.2 像方仿射的定义与合成扰动

设 $q=(r,c)^\top$，512 裁块中心 $q_0=(255.5,255.5)^\top$。每个视图一个仿射头，以更新后的相机 token 和该视图的匹配置信度、空间覆盖、匹配位移等聚合特征为输入，输出四个线性增量及两维平移。仿射定义为

$$
A_i^{crop}(q)=q_0+(I+D_i)(q-q_0)+t_i.
$$

$t_i$ 的单位为 px，$D_i$ 无量纲。可按半边长预条件化网络输出的线性增量，初始化为单位变换，并用行列不对称的平移、剪切与边缘控制点检查方向、可逆性和有效像移。参考视图固定单位仿射的协议用明确的参考 ID 维护。

令 $S_i$ 为整图像素到裁块像素的齐次变换，$\Pi_i^{init}$ 为已包含 $S_i$ 的初始 ENU 投影。校正相机的正向、反向和整图换算使用同一约定：

$$
\Pi_i^{corr}=A_i^{crop}\circ\Pi_i^{init},\qquad
Q_i^{corr}(y,U)=Q_i^{init}\big((A_i^{crop})^{-1}y,U\big),\qquad
A_i^{full}=S_i^{-1}A_i^{crop}S_i .
$$

初始固定 Up 反投影 $Q_i^{init}$ 已封装 $S_i^{-1}$ 与基础 ENU RPC 的固定 Up 逆。通过整图 RPC 接口调用时，完整顺序是先逆校正、再撤销裁块变换、最后在给定 Up 上求物方点。原始 RPC 若自带像方调整，在拟合基础模型时将其包含于有效投影，新增仿射在外层组合一次。

合成协议在裁块像素中采样前向仿射 $F_i$，令 $\Pi_i^{init}=F_i\circ\Pi_i^{base}$，因此真值校正 $A_i^*=F_i^{-1}$。参考视图清洁、目标视图零至 5 px 的条件用于阶段一和阶段二起跑。按 $F_i$ 在四角、中心的最大欧氏像移分档，另外检查逆变换的实际像移与条件数。训练样例共享原始 RGB、基准真值和裁块窗口，输入 raymap 随 $F_i$ 更新。用 $F_i$ 使行增 3、列减 2 的例子核对 $A_i^*$ 的行减 3、列增 2，再用带剪切和非零裁块偏移的样例验收整图共轭。全视图有误差时，用独立控制或相机先验处理相机与三维共同漂移，分别报告绝对与相对结果。[原规格的像素约定](sat2world_implementation_spec.md#32-像素裁切与校正方向) [阶段一像方扰动](../dataset/phase1_dataset.py)

### 6.3 高程、稠密点与米制几何损失

| 分支 | 预测与监督 |
|---|---|
| 高程 | 预测 ENU 的 $U$ 或相对局部锚点的 Up 残差。离线用基准 RPC 和高程 TIFF 构造三维真值，或读入独立点云，统一转到共享 ENU 后计算 $U$ 的米制误差 |
| 稠密三维 | 在预测 $U$ 用 $Q_i^{corr}$ 反投影得到锚点。点头输出共享 ENU 坐标或有界的局部米制残差，并对 $E,N,U$ 真值、共享轨迹和跨视点图计算米制损失 |
| 相机校正 | 对 ENU 控制点 $X_k^*$，用基准观测像素 $y_{ik}^*$ 及真值高度 $U_k^*$ 走当前校正反投影。预测结果与 $X_k^*$ 的 EN 平面误差提供米制监督。合成 $A_i^*$ 可用于校正方向与等效投影检查 |
| 联合求解 | 对预测匹配观测 $y_{ik}$，在当前三维点的 $U_k$ 处计算 $Q_i^{corr}(y_{ik},U_k)$。用其与当前 $X_k$ 的 EN 分量之差作为米制残差，联合更新像方仿射参数和 ENU 三维点 |

沿用原规格的两次阻尼更新与 Schur 消元结构。相机变量用预条件化的像方六参数，点状态用 ENU 米制坐标。用相机逆仿射和固定 Up 逆投影的 Jacobian，将像素观测噪声转成 EN 平面协方差。对平移、剪切、水平坐标和 Up 各做中心有限差分核对。弱交会、近奇异 Jacobian、域外投影、分母异常及不可逆仿射均要报告并回退。预测匹配进入求解前检查双向对应、初始 ENU 残差和相机观测分布。起跑用 16 px 的 patch 尺寸级往返容差、8 m 的初始 ENU 残差阈值，以及每视图至少 6 条轨迹覆盖至少 3 个象限。求解对观测协方差做白化，约束不足或更新被拒绝时保留初值。分开记录二维匹配误差、相机像素重投影与 ENU 米制误差。高程导出若需要绝对椭球高，用完整 ENU 点逆变换。后续点云、高斯与渲染相机继续共用场景 ENU。[现有几何训练入口](../scripts/geometry_train.py)

## 7. 迁移和验收顺序

| 顺序 | 实现与验收 |
|---|---|
| 1. ENU 帧与 RPC | 新增离线拟合命令和缓存。验证固定 Up 几何、行列方向、已有像方调整、整图与裁块组合、独立像素和层间的正逆残差 |
| 2. 数据和标签 | 用同一物方控制点检查各视图和各裁块的 ENU 真值一致性。确认 `raymap[...,7,3]`、稳定视图顺序，以及场景条件和折线字段移除 |
| 3. 多视阶段一 | 接入新的 patch 和相机残差。先用双视核对与现有基线的差异，再短跑三视和四视，验证每场景编码一次、边数、低重叠边输出及真实反传 |
| 4. Ω 微调 | 完成指定五层的 LoRA，核对零增量等价、梯度和真实更新。重载须恢复 Ω 内的 LoRA 张量。几何编码重新初始化，可把旧匹配头的形状兼容迁移作为对照 |
| 5. 几何阶段二 | 从阶段一状态初始化。先验收同一像方仿射跨地理／ENU 投影的组合、已知对应、整图裁块换算和梯度，再用预测匹配联立估计像方仿射与 ENU 点。检查稀疏、稠密和相机米制误差是否同时改善 |

4090 起跑沿用每卡一场景、512×512、BF16、累积 4 和 Ω 激活重计算。按 2、3、4 视分别实测容量。数据清单与检查点记录 ENU 原点协议、RPC 拟合体积、留出误差预算、七层 Up、汇聚网格、实际更新数和 Ω 适配组。旧实跑提供设备和训练接口基线。新路线由 ENU RPC 留出精度、多视覆盖和目标匹配指标共同验收。 [现有单卡训练入口](../scripts/phase1_match.py) [既有单卡实测](phase1_matching_4090.md)

## 8. JAX 样例实现验收

### 8.1 几何和更新检查

使用 JAX 已校验的原训练与验证划分，位于 `data/jax_data/verified_train_val`。三视训练每个微批包含一个场景，四次累积后执行 AdamW。阶段一用 8 个训练裁块和 3 个独立验证裁块，每个验证裁块分别生成零扰动与轻扰动副本。阶段二以第 30 步匹配检查点初始化，用三视运行，并输出每个视图的像方仿射和 128×128 ENU 点图。

- **离线拟合精度。** 对三视清单使用的 22 个相机，独立采样 29,282 个像素与 Up 控制点，经过 ENU→经纬高直接对照原 RPC。最差相机的 p95 为 0.002745 px，最大误差为 0.002887 px。ENU 转换与本机 PROJ 的最大轴向差为 1.66e−9 m。几何记分基于样例声明的椭球高假设。
- **权重与训练。** Ω 第 4、11、17、23 层在关几何、LoRA 零增量时与官方聚合器逐元素一致。实际训练检查点中的 Ω 参数只有指定五个 block 的 20 个 LoRA 张量，共 245,760 个。所有目标 LoRA block 每次更新都有非零梯度。2／3／4 视输出分别包含 2／6／12 个有向对。匹配第 30 步和几何第 14 步的独立重载验证逐项一致，且优化器、调度器和累计步骤一致。
- **回归测试。** 新增 7 项 ENU 回归和已有 6 项阶段一回归通过。覆盖坐标往返、像方仿射方向和共轭、相机与点的解析 Jacobian、有可靠观测的联合收敛、无有效轨迹时回退，以及 LoRA 初始等价和分区汇聚。此处的质量数据是固定样例结果。

| 运行 | 实际更新 | CUDA reserved 峰值 | 产物 |
|---|---:|---:|---|
| 双视匹配 | 2 | 4188 MiB | `work_dirs/enu_jax_match2` |
| 三视匹配 | 30 | 4912 MiB | `work_dirs/enu_jax_match3` |
| 四视匹配 | 2 | 5716 MiB | `work_dirs/enu_jax_match4` |
| 三视联合几何 | 14 | 5142 MiB | `work_dirs/enu_jax_geometry3_gated` |

### 8.2 配准质量和条件

三视匹配在相同留出数据上，候选 Recall@4 从 10.23% 升至 14.83%，预测距离 p50 从 90.69 px 降至 56.20 px，2 px 准确率达 0.74%。默认验证阈值的已知无匹配拒绝率为 0%。

阶段二第 14 步使用网络预测的匹配。地理留出的高度 MAE 为 4.72 m、稠密点 ENU 误差均值为 4.96 m。求解前后的入选匹配残差从 1.75 m 降到 1.45 m，独立控制点的像素误差从原相机的 0.438 px 升到校正后的 1.437 px。当前网络匹配精度、无匹配识别和相机校正精度均未达到可部署要求。米制残差下降仅表示当前观测的拟合改善。

受控诊断在同一批 JAX 验证样本上用第 12 步的权重、已知对应和 16 个 ENU 控制点运行，独立控制像素的相机误差从 0.438 px 降至 0.164 px，匹配几何残差从 0.967 m 降到 0.057 m。控制样本来自有标签的 JAX 数据，其作用是核验求解接口及控制约束。运行预测路径时，几何估计函数输入图像、ENU raymap、相机与配置。 [米制联合求解](../geometry/enu_bundle.py) [几何估计函数](../loss/enu_geometry_objective.py)

### 8.3 复现入口

配置使用 `default_configs/enu_train_4090.yaml`。在仓库根目录运行下例。选择新运行目录可完整复跑两个阶段，换成实际运行目录与对应的检查点可重载评价。设置 `--views 2` 或 `--views 4` 可重复对应档位。离线拟合可先用 `--preflight-only` 生成，RPC 通过独立缓存供两阶段和后续验证共用。

```bash
stage_python='/media/andylau/新加卷/vggt-omega/.venv-vggt-omega/bin/python'
stage_weights='/media/andylau/新加卷/vggt-omega/weights/vggt_omega_1b_512.pt'
stage_data='data/jax_data/verified_train_val'
stage_common=(--config default_configs/enu_train_4090.yaml
  --data-root "$stage_data/Sat2World_train" --val-root "$stage_data/Sat2World_val"
  --omega-weights "$stage_weights")

"$stage_python" -m scripts.phase1_match "${stage_common[@]}" \
  --work-dir work_dirs/enu_local_match --max-updates 30

"$stage_python" -m scripts.phase1_match "${stage_common[@]}" \
  --stage geometry --work-dir work_dirs/enu_local_geometry \
  --init-from work_dirs/enu_local_match/last.pt --max-updates 14

"$stage_python" -m scripts.phase1_match "${stage_common[@]}" \
  --stage geometry --work-dir work_dirs/enu_local_geometry \
  --checkpoint work_dirs/enu_local_geometry/last.pt --eval-only
```

阶段一的 `*_pairs.pt` 保存各有向对的源像素、目标候选、置信度和接受标记。阶段二的 `*_enu_geometry.pt` 保存基础 ENU RPC、像方仿射、整图与裁块变换、稠密点和有效轨迹。主线的 `verification_summary.json` 汇总实跑更新、显存、RPC 独立检查和重载。采样清单、验证 JSON、检查点和优化器配置均与运行一同保存。 [单卡入口](../scripts/phase1_match.py) [实跑配置](../default_configs/enu_train_4090.yaml) [回归测试](../tests/test_enu_pipeline.py)

## 9. 示例数据全量阶段一训练与 TensorBoard

### 9.1 训练和监控口径

专用配置 `default_configs/enu_stage1_full_4090.yaml` 使用包内原有训练与验证划分。24 个训练裁块覆盖当前可用的 3 个训练场景，6 个留出裁块覆盖当前的 6 个验证场景，各生成零扰动和轻扰动两个验证样本。默认三视、50 个 epoch，每个 epoch 将配置清单里的 24 个样本各读一次。单卡每个 batch 是一个裁块场景，积累 4 个 batch 后更新。无跳过窗口时总计 1200 个训练 batch、300 次 AdamW 更新。每 5 个 epoch 和训练末尾运行一次验证。每个 epoch 结束保存 `last.pt`，小规模续训可以从任意已保存的累积边界开始。

终端和运行目录的 `events.jsonl` 每个训练 batch 都记录 epoch 内序号、全局 batch 号、场景和视图、状态、各分支损失、有效监督数、学率和耗时。TensorBoard 统一使用全局 batch 号作为横轴，记录 batch 与 epoch 的 loss、更新时的梯度范数与学率，以及验证 loss 和匹配指标。每个 epoch 用实际首个训练 batch 的前向预测生成一张图。画面上排是真值，下排是同一批源查询的普通模型预测，最多显示 12 个空间分散的点。上下对应点使用相同颜色和编号。训练专用的真值引导细化窗口只用于损失，图中的预测来自正常候选路径。

TensorBoard 路径是运行目录里的 `tensorboard/`，图像标签为 `matches/epoch_first_train_batch`。常用标量为 `train/batch/loss/total`、`train/epoch/loss/total`、`train/update/lr/lora` 和 `validation/matching/all/accuracy_2px`。

### 9.2 启动命令

在仓库根目录执行。此配置实测使用本机 `geo` 环境的 CUDA PyTorch 及 TensorBoard，并由 `PYTHONPATH` 加载同一台机器上的 Ω checkout。

```bash
PYTHONPATH='/media/andylau/新加卷/vggt-omega' \
/home/andylau/anaconda3/envs/geo/bin/python -u -m scripts.phase1_match \
  --config default_configs/enu_stage1_full_4090.yaml \
  --data-root data/jax_data/verified_train_val/Sat2World_train \
  --val-root data/jax_data/verified_train_val/Sat2World_val \
  --omega-weights '/media/andylau/新加卷/vggt-omega/weights/vggt_omega_1b_512.pt' \
  --work-dir work_dirs/enu_stage1_full
```

在另一终端运行 TensorBoard，浏览器访问 `http://127.0.0.1:6006/`。查看测试和其它运行时可把 `--logdir` 改为 `work_dirs`。

```bash
/home/andylau/anaconda3/envs/geo/bin/python -m tensorboard.main \
  --logdir work_dirs/enu_stage1_full/tensorboard \
  --host 127.0.0.1 --port 6006 --load_fast=false
```

续训用同一配置、同一数据和同一运行目录，在训练命令末尾追加 `--resume work_dirs/enu_stage1_full/last.pt`。首次训练可用 `--epochs` 改变总预算，恢复时沿用相同参数。只想中途停在某个更新边界进行检查时可加 `--max-updates`，该参数仅影响本次运行的停止位置，epoch 的整体调度保持一致。

### 9.3 实跑验收

在 `work_dirs/enu_stage1_tb_smoke` 用正式清单实跑两个 epoch，在第 12 个 batch 结束后保存并重启。最终逐项核对了 48 条连续 batch 日志、12 次实际更新和两个各覆盖全部 24 个样本的 epoch。TensorBoard 的两张首批图分别落在全局 batch 1、25。训练各分项 loss 有 48 个点，epoch loss 有 2 个点，更新学率有 12 个点。两个 epoch 的平均总 loss 为 14.2594、12.0962。另以 5 个样本、梯度累积 4 的测试核对 epoch 结尾的小窗口和中途恢复逻辑。
