# 阶段四 3DGS 单机多卡训练

使用 `feature/stage4-3dgs-ddp`。阶段四的 256 网格与 512 全像素配置都可接入现有在线 ENU DDP 训练循环。完整训练默认采用 512 预测网格和 512 渲染，包含留出视图融合渲染、单源跨视监督以及阶段三匹配、仿射和三维监督。

## 实现方案

1. **全量数据与分片。** rank 0 构造并缓存场景索引，通过 CPU/Gloo 控制组向各 rank 广播采样器和数据清单。每轮所有合格训练场景各占 `--crops-per-scene` 个裁块。默认留出 RPC 协议使用三至四张源图和一张监督图，因此一个场景至少需要四张能裁块的影像。索引过滤原因写入 `data_manifest.json`。场景排列、首视图、扰动和裁块由原 `SceneSamples`、`SceneCursors` 与在线 ENU 采样器生成。留出 RGB 只在监督路径读取。采用 `--all-scenes` 时整份训练根参加训练，仍有每个组合内部的留出渲染监督。独立验证集通过另一目录提供。
2. **前后向与失败处理。** 每卡每微步处理一个场景。阶段三及 3DGS 的损失都在同一个 DDP forward 内计算，NCCL 负责梯度归约。每次更新最多使用卡数乘 `--accumulate-steps` 个场景。尾批空位和不可用裁块用零权重参与同步，梯度按有损失的真实场景数求平均。融合渲染失败但有几何监督时，保留该场景的几何更新。任一 rank 的非有限损失或梯度使所有 rank 一起跳过更新。几何与高斯头保留原有独立裁剪。A100 的 `--precision auto` 选择 BF16，V100 选择 FP16 并启用 GradScaler。RPC/gsplat 数值路径继续使用既有全精度计算。
3. **日志。** 沿用原 `E B V U L M A I H XY 3D R dt T ETA` 单行格式，在耗时前增加 `RL` 融合渲染损失、`P` 融合 PSNR、`XP` 单源跨视 PSNR、`GS` 高斯数量和 `AC` alpha 覆盖率。每行汇总一个全局更新。坏裁块及渲染失败原因可在 `events.jsonl` 的场景记录中查看。TensorBoard 在 `train` 和 `validation` 下只写仿射、高程、XY、匹配和渲染损失五项标量。只有 rank 0 写事件。训练和验证继续使用 `*/render` 与 `*/cross_view` 图像标签，512 全点配置包含 `*/render/low_view_rgb` 约 45° 的预览。
4. **提交和恢复。** rank 0 持有运行目录锁。每次提交记录模型、优化器、调度器、GradScaler、每 rank RNG、全局样本游标、轮级累加器与 JSONL 的提交字节位置。保存由原子替换完成，在初始、配置间隔、轮末、验证、达到停止点或收到可处理信号时执行。重启时回滚未提交日志并恢复 TensorBoard 游标。精确恢复要求卡数、精度、数据清单及有效配置一致。阶段三 checkpoint、旧单卡阶段四 checkpoint 以及换卡数的 checkpoint 均通过 `--init-from` 在新目录初始化，重建优化器和调度器。

## 服务器准备

沿用已有几何分布式环境，增加与该环境 PyTorch、CUDA 匹配的 gsplat 和 OpenCV。本机验证组合为 PyTorch 2.5.1+cu118、gsplat 1.5.3 和 opencv-python 4.10.0.84。使用 JIT 构建 gsplat 时，服务器需有匹配的 CUDA 工具链。先确认所有 GPU 对 Python 可见。训练启动时先由 rank 0 加载 gsplat CUDA 扩展。后续 rank 通过缓存根目录的进程锁加载，避免 gsplat JIT 并发修改同一个构建目录。权重与全量数据单独复制到服务器，保持实际目录与命令一致。

## 启动全量训练

下面沿用几何分布式的单机四卡与自动重启方式。示例用当前 256 阶段四最优检查点初始化，也可指向经过验收的 512 阶段四权重。全量根下每轮使用两次裁块，未指定独立验证根。

```bash
cd /data/Sat2World
export OMP_NUM_THREADS=2 MAX_JOBS=2

DATA_ROOT=./data/JAX_train
INIT_CHECKPOINT=./weights/stage4_4090_256_512_96k_5000ep/best.pt
RUN_DIR=./work_dirs/stage4_jax_512_full_ddp

python -m torch.distributed.run \
  --standalone --nproc-per-node=4 --max-restarts=3 \
  -m scripts.stage4_3dgs \
  --distributed --precision auto --auto-resume \
  --config default_configs/enu_stage4_3dgs_512_full_4090.yaml \
  --data-root "$DATA_ROOT" --all-scenes --crops-per-scene 2 \
  --omega-weights ./weights/vggt_omega_1b_512.pt \
  --init-from "$INIT_CHECKPOINT" \
  --workers 1 --accumulate-steps 1 --epochs 100 \
  --work-dir "$RUN_DIR"
```

首次可加 `--preflight-only`，检查场景资格、源文件指纹和每轮裁块预算。再用正式命令附加 `--max-updates 2` 验证 NCCL、真实反传及保存。去掉它后用同一条命令继续训练，学习率计划一直按完整 epoch 数建立。若需要独立验证，去掉 `--all-scenes`，使用与训练根不同的 `--val-root`。从阶段四初始化并使用几何保护选模时，同时添加 `--geometry-reference ./weights/stage3_enu_ray_relative_normal_finetune_100ep/last.pt`；可加 `--export` 保存通过筛选的点云导出。

```bash
tensorboard --logdir "$RUN_DIR/tensorboard" --host 127.0.0.1 --port 6010
```

可从本机使用 SSH 将服务器 6010 端口转发到本地，然后访问 `http://127.0.0.1:6010`。

## 只训练高斯头

在阶段四训练命令上追加 `--gaussian-head-only`。它等价于 `--mode frozen` 和 YAML 中的 `stage4.mode: frozen`。Ω、LoRA、匹配头、射线融合、仿射头，以及高程和三维点预测全部冻结。模型仍用冻结的几何权重计算高斯中心和多视特征。融合和单源渲染损失只更新当前配置使用的高斯属性头。

从联合训练切换时，用新的 `--work-dir`，并通过 `--init-from` 指定阶段三或阶段四的 checkpoint。若开启独立验证和几何选模，从阶段四初始化仍需提供对应的阶段三 `--geometry-reference`。对已经用冻结模式开启的运行，可用原配置和 `--auto-resume` 续训。

## 更新耗时与日志写入

终端 `dt` 统计一次更新到报告归集结束。JSONL 更新记录中的 `wall_seconds` 统计相邻两次报告间的墙钟间隔，包含上一更新随后的日志、预览归档或保存等等待。`previous_jsonl_seconds`、`previous_console_seconds`、`previous_tensorboard_seconds` 和 `previous_checkpoint_seconds` 记录上一更新对应的写入环节。未保存时 checkpoint 项为零。

每步 TensorBoard 的标量合并写为一条事件，保留每条曲线的标签和值。JSONL 的逐场景和更新记录也合为一次追加，记录本身仍为独立的 JSON 行。可用原命令继续已有训练，合批及新增计时字段不影响 checkpoint 兼容性。

## 从已有阶段四运行快速启动

同一份固定数据已经在另一节点成功开始阶段四全量训练时，可以在新节点的原启动命令加入：

```bash
--reuse-data-manifest ./work_dirs/stage4_jax_512_full_from_stage3_ddp/data_manifest.json
```

参数指向旧运行目录的 `data_manifest.json`。保留 `--all-scenes`、相同数据根和原有的 TIFF 索引目录。启动时只读取两份现成 JSON，核对路径与场景清单，复用已记录的文件指纹。新训练可用不同的 `--crops-per-scene`，本次运行的清单会记录新的每轮裁块数。各 rank 在自己首次用到场景时计算 RPC 裁块可用范围，并在进程内缓存。预检在此流程中是可选的。

`--reuse-data-manifest` 适用于源文件保持不变的情况。若换数据或修改源文件，重新走常规启动或完整预检。清单可以用于从阶段三初始化的新训练。复用清单时，如果命令未指定指纹算法，沿用清单已记录的算法。路径或采样参数不一致时，启动日志会列出字段及其保存值和请求值。续训时由 checkpoint 核对完整训练清单与原配置，续训命令使用该 checkpoint 原有的 `--crops-per-scene`。

## 慢 NAS 上一次预检，多次启动

对于固定的训练数据，先用普通 Python 执行一次预检，将 TIFF 索引、合格场景、RPC 裁块可用范围和源文件指纹写入完整快照。直接运行预检可以在作业开始前完成耗时 I/O，避免其他 rank 在 Gloo 中等待。

```bash
PREPARED=./work_dirs/enu_data_index/JAX_train_stage4_512.prepared.json

python -u -m scripts.stage4_3dgs \
  --preflight-only \
  --config default_configs/enu_stage4_3dgs_512_full_4090.yaml \
  --data-root ./data/JAX_train --all-scenes --crops-per-scene 2 \
  --prepared-data "$PREPARED" \
  --work-dir ./work_dirs/preflight_stage4_jax_512
```

预检成功后，正式训练和后续续训都在原启动命令中加入 `--prepared-data "$PREPARED"`。保持相同的数据路径、分辨率、采样和指纹参数。该参数允许跳过整个数据准备过程的逐文件检查。实际训练仍从原数据根读取 RGB、DSM 和 RPC。若源数据或采样设置有变，重新执行上述预检。需要同时重建 TIFF 索引时，可在该预检命令上另加 `--refresh-data-index`。

原有的哈希命名 TIFF 索引 JSON 继续由 `--data-index-cache` 所指目录管理。给 `--prepared-data` 使用一个单独的 `.prepared.json` 文件。若同一份数据在 V100 节点访问更快，可以在那里执行这次预检，再在 A100 节点读取结果。两端使用相同的绝对工程和数据路径，以及相同的采样设置。

快照沿用原 `data_manifest.json`，因此同一数据的现有 `last.pt` 可以正常通过数据清单校验。阶段四 Gloo 控制组超时与 NCCL 对齐为两小时，作为普通启动路径和其他控制操作的额外余量。使用已准备好的快照可直接避免长时间的启动广播等待。

## 更换节点后排查数据索引

索引按真实数据根绝对路径查找。即使 JSON 文件不变，命中前仍会检查数据根、场景目录、视图目录和 RGB 文件的元数据，包括大小、mtime 和 ctime。索引只缓存路径与 TIFF 尺寸。运行清单还会单独计算 RGB、DSM、RPC 的文件指纹。

启动日志标出 `Resolved training root`、`lookup`、`verifying`、`hit`、RPC 裁块可用范围和文件指纹。有效索引可直接读取，只有缺失、失效或主动刷新时才等写锁。命令加 `--preflight-only` 可以不启动模型或 gsplat，只验证数据准备。单机排查时直接用 `python -m scripts.stage4_3dgs`，用独立的 `--work-dir` 记录结果，并保留训练使用的 `--data-index-cache`。NAS 上的缓存路径需要排查时，可把已存在的原样 JSON 复制到节点本地目录并通过 `--data-index-cache` 指向该目录，数据元数据仍会校验。

## gsplat 首次构建失败

若日志同时出现 `getcwd`、无法创建 CUDA 对象文件和 gsplat 构建目录的 `lock` 或 `.so` 丢失，先更新此分支，然后在服务器上选择一个新的本机扩展缓存目录。V100 用 `7.0`，A100 用 `8.0`，按实际设备选择。使用同一个缓存目录重跑可以复用编译结果。

```bash
export TORCH_CUDA_ARCH_LIST=7.0
export TORCH_EXTENSIONS_DIR="$(mktemp -d "${TMPDIR:-/tmp}/sat2world-gsplat.XXXXXXXX")"
export MAX_JOBS=2
```

执行原训练命令并保留原 `--work-dir` 和 `--auto-resume`。启动日志会先显示 `Preparing gsplat CUDA extension on rank 0`，随后显示 `gsplat CUDA extension ready`。首次 JIT 仍需要可用的 CUDA 工具链。若单次编译仍失败，用 Ninja 输出中第一条具体的编译器错误排查。

## 训练吞吐诊断

在原训练命令上追加 `--profile-updates 12`，记录启动或续训后的前 12 次更新尝试。每个场景的分段用时写入 `events.jsonl` 的 `compute_profile_seconds`，每个更新记录各段最大值 `compute_profile_max_seconds`。常规更新还记录 `wall_seconds`、`max_input_wait_seconds`、`report_sync_seconds` 以及上一轮的保存耗时。对比第一轮之后的墙钟时间，避免把首批预览和断点保存算进普通更新。

- `transfer` 是本批模型输入与监督的设备传输耗时。CPU 样本等待单独记录。
- `forward` 统计 DDP 前向调用的总耗时，`objective_forward` 统计进入模型封装后的完整目标函数用时。同一 rank 上两者的差值有助于估计 DDP 包装和额外输入搬运的耗时。
- 几何前向、几何损失、512 RPC 表面构造、融合及单源渲染都包含在 `objective_forward` 内。不同环节的跨卡最大值可能来自不同 rank。
- `backward_ddp` 同时包含反向计算和 DDP 梯度同步。用各 rank 的明细可以查看是否有慢 rank。
- 计时时会主动同步 CUDA。用该模式定位瓶颈，测正式吞吐时关闭它。阶段四 TensorBoard 继续使用原有的五项标量和图像。

两个运行时开关都可以用相同的断点和样本序列做对照。

- `--disable-activation-checkpointing` 保留 Ω 和射线注意力的前向激活，减少反向重算。按单卡峰值显存评估是否开启。
- `--gpu-render-coverage` 将基于干净 RPC 的固定覆盖掩码放到该 rank 的 GPU，保留 FP64 与原有效像素判定。CPU 预取有明显等待时优先试验。

两个开关兼容同配置的现有 `last.pt`。比较两种执行策略时使用独立目录中的相同断点，以保证样本和更新位置一致。阶段四仍按配置联合训练几何，并保留 512 全密度、融合和单源渲染监督。

## 单卡与多卡的裁切搜索加速

当 `events.jsonl` 显示输入等待占主导，且 CPU 回放中一次裁块触发几十至数百次 `read_reference_dsm` 和 `overlap_check` 时，可在训练命令中添加 `--guided-crops`。它也适用于直接用 Python 启动的单卡全场景训练。原有断点可以显式开启一次。程序保留优化器、调度器、随机状态和游标，将切换位置写入 `enable_guided_crops` 事件。从新保存的断点恢复时自动沿用此策略。

新策略先按种子抽取组大小、参考视图、参考窗以及其余视图的尝试顺序。在固定参考窗的地面高程与 ENU 下逐张投影候选。随着视图增加，公共交集只会缩小，并集只会增大，因此某张视图加入后使联合 IoU 低于阈值时，可以跳过它。达到目标数量后，仍需认证各视图随机裁切范围的联合 IoU 下界，并复核实际裁切的联合 IoU。每种大小最多探索八个随机参考视图，全部失败后使用原完整搜索。新的候选优先级会改变同一游标选到的视图和窗口。验证集继续使用原策略。

在已有工作目录上分别执行两次回放即可比较，整个过程只读。例如：

```bash
python -m scripts.profile_stage4_data "$RUN" --cursor 52 65 --repeats 2 --no-guided-crops
python -m scripts.profile_stage4_data "$RUN" --cursor 52 65 --repeats 2 --guided-crops
```

对照 `total_seconds`、参考 DSM 读取次数、`footprint_projection` 调用数、实际 IoU 和下界。`crop_search` 表示最终使用的搜索策略。`footprint_projection` 单独计时后，`overlap_check` 只含其余独占时间。第一次回放还包含当前进程首次读取场景 RPC 的开销。端到端吞吐用 `python scripts/diagnose_stage4_events.py "$RUN" --last 50` 的 `wall_crops_per_second` 和 `max_input_wait_seconds` 评估。新运行的环境文件会记录实际 worker 数。

## 每卡场景批量前向

阶段四可设置 `--batch-size`。它定义每张卡在一次前向中最多处理的独立场景数，默认是 1。同视图数的场景在 Ω 编码与稠密神经解码时共享 batch 维。不同视图数各自成组。每个场景继续使用自己的 ENU、相机、高斯预算、投影和渲染监督。批末样本不足时按实际数量处理。

每次更新的计划样本数为每卡 `batch-size × accumulate-steps`，再乘卡数。已有单卡 `--accumulate-steps 8` 的阶段四任务，可以带 `--auto-resume --batch-size 2 --accumulate-steps 4` 续训。断点检查使用乘积，保留原来的样本游标和调度器更新频率。相同样本的批量 CUDA 算子可能产生小幅数值差异。

`environment.json` 记录请求的 `batch_size`，每条场景事件里的 `encoder_batch_size` 记录实际共享编码的场景数。混合视图数、无效裁块或 epoch 尾批可能使实际值下降。比较批量训练时，使用相同断点、worker 数和每次更新的样本数，并观察每秒场景数和单卡峰值显存。

## 本地验收范围

- 两进程 CPU/Gloo 对阶段四 DDP 更新做数值验证，包括梯度累积、尾批补位、部分裁块失效和全组空裁块。与串行使用同样有效场景的更新结果逐项比较通过。原阶段三的信号中断、模型和优化器精确恢复测试也继续通过。
- 本机 4090 用 torchrun 和 FP16 完成全场景 512 全点训练，从 U1 恢复至 U4。六个场景游标连续，更新场景数为 2、1、2、1。核对了 GradScaler、RNG、提交日志字节位置、原有匹配/几何标签以及 512 的融合、单源和低视角图。
- 同一张 4090 上用 BF16 和独立验证根完成两步更新，检查了原有验证匹配、几何和损失字段、3DGS 指标以及全部预览。全量预检另外验证了三场景、51 张影像的数据根。57 项 ENU 回归测试通过。
- 本机仅有一张 GPU。四卡 NCCL、目标服务器数据预检、实际显存与吞吐留待目标服务器的 `--max-updates 2` 验收。

## 单卡预取与本地镜像

服务器上一次更新累计 32 个场景时，单次前向也取 32 个场景会让 GPU 等到最后一个场景才开始计算。设置 `--batch-size 4 --accumulate-steps 8` 可把同一次更新分成八组，每组到齐即可开始计算。原有游标、每次更新的计划场景数以及学习率调度可从断点恢复。

- `--loader-backend process` 让每个 worker 在独立 CPU 进程内准备裁块。默认线程模式仍可用于 A/B。进程只接触 CPU 数据。固定游标的裁切和增强随机数与 worker 数无关。
- `--prefetch-crops 32` 将每卡在途裁块上限扩到 32，包含正在执行和已经完成的任务。推荐以 4～6 个进程、`--worker-threads 1` 起测，依据任务的 CPU 配额和宿主内存调整。多卡时 worker 和队列深度按卡计。
- 冻结几何时可以指定 `--frozen-diagnostics-every 32`，按全局裁块游标周期记录完整几何诊断，并在预览时记录匹配及几何图。快速仿射与稠密点误差和渲染指标继续按裁块计算。设为 0 时仅在预览时跑完整诊断。联合训练仍执行完整几何损失。
- NFS 元数据耗时较高时，把不可变的训练集复制到节点本地 SSD。镜像需要足够的磁盘空间。镜像生成器校验清单里的文件指纹，保留 TIFF 的附属掩码，复制完成后才发布。原 manifest 和断点继续记录原数据集身份。节点被回收后在新节点重建镜像。

```bash
RUN=./work_dirs/1214_stage4_jax_512_1A100_512_640k
LOCAL_DATA=/path/on/local/nvme/JAX_train_sat2world
python -m scripts.stage4_local_data "$RUN/data_manifest.json" "$LOCAL_DATA" --workers 8
```

在训练命令中保留原 `--data-root` 与 `--reuse-data-manifest`，并加入 `--local-data-root "$LOCAL_DATA"`。镜像路径应指向节点本地文件系统。可以用 `findmnt -T "$(dirname "$LOCAL_DATA")"` 检查。

对照实验使用相同范围和同一断点。数据回放可用 `python -m scripts.profile_stage4_data "$RUN" --cursor {251..298} --workers 4 --threads 1 --loader-backend process --prefetch-crops 32 --local-data-root "$LOCAL_DATA"`。逐项切换线程与进程，以及有无本地镜像。正式训练比较同等规模的更新区间，用 `diagnose_stage4_events.py` 检查 `wall_crops_per_second`、`max_input_wait_seconds` 和峰值显存。

## 可选的 H5 数据输入

H5 只在安装 `h5py` 后启用，原 TIFF/RPC 目录仍可以用原命令读取。打包是一项独立操作，可以直接在共享盘上生成 H5 并重复使用。以下命令先打包 3 个场景作试验。省略 `--scene-ids` 会打包整个数据根。可用 `--data-index-cache work_dirs/enu_data_index` 复用已生成的 TIFF 索引。只在需要与 SHA-256 manifest 对照时加 `--sha256`。

```bash
python -m pip install h5py
python -m scripts.pack_stage4_h5 ./data/JAX_train ./data/JAX_pilot.h5 \
  --scene-ids 28 120 239 --chunk-side 256 --compression lzf \
  --data-index-cache work_dirs/enu_data_index
```

H5 保存原始 TIFF 像素、位深、nodata、RGB 数据集掩码、原始 RPC 文本、视图索引和源文件指纹。默认使用 256×256 空间块与无损 LZF，另可选择 `gzip` 或 `none`。打包按条带读取原图，按源文件数显示进度及预计剩余时间，发布前验证文件未变更并关闭 H5。归一化、RGB 无效像素处理、高程无效值填充、RPC 文本解析和裁块监督沿用原逻辑。

全量打包时，可以加 `--workers 4` 并行执行源文件读取、TIFF 解码和指纹检查。一个写入线程按原顺序生成 H5。并行队列有界，大栅格沿用条带读写。打包完成前会打印等待预读的时间及写入阶段耗时。若源数据与输出都在同一个 NFS 上，实际收益取决于共享盘的并发能力。省略 `--workers` 使用原来的串行打包。

在阶段四全场景训练命令中加入 `--h5-data PATH`。启用该选项时，可以省略 `--data-root`。每个进程按需打开 H5 并只读取对应像素窗口。可以带 `--reuse-data-manifest` 在原运行目录续训，程序按原 manifest 校验包内的训练视图和源指纹；子集包适合独立试验目录。若需要使用已有的全量断点，H5 必须包含原 manifest 的全部训练场景。

下面两次回放使用相同的场景集和游标。预检只写入轻量清单。需要原 TIFF 场景索引来运行 TIFF 基线。

```bash
PILOT=./work_dirs/stage4_h5_pilot
python -m scripts.stage4_3dgs --all-scenes --h5-data ./data/JAX_pilot.h5 \
  --crops-per-scene 8 --preflight-only --work-dir "$PILOT" \
  --config default_configs/enu_stage4_3dgs_512_full_4090.yaml

python -m scripts.profile_stage4_data "$PILOT" --cursor {1..24} --repeats 3 \
  --threads 1 --workers 4 --loader-backend process --prefetch-crops 16 \
  --guided-crops --gpu-render-coverage

python -m scripts.profile_stage4_data "$PILOT" --cursor {1..24} --repeats 3 \
  --threads 1 --workers 4 --loader-backend process --prefetch-crops 16 \
  --guided-crops --gpu-render-coverage --h5-data ./data/JAX_pilot.h5
```
