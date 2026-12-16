# Sat2World 单机多卡全量训练与断点续训

## 训练方式

在一台机器上用现有 PyTorch 环境启动 scripts.phase1_match。使用 PyTorch 自带的 torchrun 或 python -m torch.distributed.run 启动时，每张 GPU 对应一个进程，进程按 LOCAL_RANK 选卡，GPU 张量使用 PyTorch CUDA 构建提供的 NCCL。PyTorch 含 Gloo 时，数据清单、指标和随机状态等 CPU 对象通过本机 Gloo 组传输。CPU 预取与文件锁使用 Python 标准库，沿用工程已有的 Ω、地理数据和 TensorBoard 环境。每个样本是一个裁块组合，默认包含 3–5 视。组合内的注意力、匹配、仿射与 ENU 三维监督都在本卡完成。阶段一、二、三共享同一分布式训练入口，阶段三可以一次编码多个场景。 [PyTorch DDP](https://docs.pytorch.org/docs/2.3/generated/torch.nn.parallel.DistributedDataParallel.html)

| GPU | --precision auto 的运行精度 | 恢复状态 |
| --- | --- | --- |
| A100 80GB | BF16 | FP32 参数和 AdamW 状态 |
| V100 32GB | FP16 | FP32 参数和 AdamW 状态，加动态 GradScaler |
| 显式 --precision fp32 | FP32 | FP32 参数和 AdamW 状态 |

所有 rank 协商同一精度。任一 GPU 缺少原生 BF16 时，auto 为整个作业选 FP16。RPC 反投影和原有敏感算子沿用各自的 FP64/FP32 路径。V100 使用包含 sm_70 的 PyTorch CUDA 构建，不依赖额外安装 FlashAttention。同一台机器上选用同型号 GPU 时，各 rank 的速度通常更接近。 [NVIDIA A100 与 V100 Tensor Core 精度](https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/compute-capabilities.html)

在包含全部 scene_* 的数据根目录上使用 --all-scenes。已有两份数据根时，使用 --data-root 主目录 --val-root 另一目录 --merge-val-into-train。全量训练会列出过不了最小视图数的场景及其可用视图数，并把它们记录到 data_manifest.json 的 excluded_train_scenes 中。所有可用场景进入训练。--all-scenes 默认每个可用场景每轮一个组合。--crops-per-scene 2 将每个可用场景的组合数设为二。训练仍检查裁块覆盖率及局部 RPC 的有效性。

首次启动时，rank 0 探查各 TIFF 的尺寸，并把场景、视图、文件路径和影像尺寸写到 work_dirs/enu_data_index。缓存按数据根目录区分，同一工程目录中启动的 smoke、正式训练和断点续训可以共用。也可用 --data-index-cache 指向持久化的共享目录，数据目录可保持只读。启动日志显示 `[startup][data-index] hit` 时，通过目录和影像文件的元数据验证后直接读取索引。目录结构或影像文件发生变化时会重建索引。需要主动重建时，可在一次预检中加 --refresh-data-index。

每次启动仍会检查场景的 RPC 几何是否满足采样要求，并建立用于断点恢复的数据指纹。默认指纹使用训练源文件的路径、大小和纳秒修改时间。需要逐文件校验内容时，新建作业及以后恢复均使用 --dataset-fingerprint sha256，rank 0 在每次启动时读取源文件计算 SHA-256。训练期间保持数据版本固定。

## 实现

1. **场景分片。** [在线 ENU 采样器](../dataset/enu_epoch_dataset.py) 为全局样本生成裁块、首视图、扰动、局部 ENU 和重拟合 RPC。每轮按相同种子打乱全局 slot。进程按全局游标和 rank 取自己的样本，--workers 控制每个 rank 的 CPU 预取并发。预取只准备样本，训练游标在更新边界推进。恢复时可从同一游标重新生成对应输入。
2. **梯度同步。** [分布式训练循环](../engine/enu_ddp.py) 将原有 objective 包装在 DDP 的 forward 内，注意力和几何解码都经过这一入口。一次有效更新最多处理 `GPU 数 × 每卡 batch size × 累积步数` 个场景。前几个微步用 no_sync，最后一次反向同步。轮尾不足一组卡时，空 rank 用零权重占位参与同步。若这个更新有 N 个真实场景，真实样本的本地损失乘以 world_size/N，再由 DDP 求平均，梯度等于对这 N 个场景取平均。一个 rank 遇到非有限损失或梯度时，各 rank 一起决定跳过该更新，调度器只在实际更新时前进。
3. **日志。** rank 0 在 events.jsonl 中写所有真实场景和全局更新，终端沿用单卡的紧凑格式。每次全局更新打印一行，B 显示这次覆盖的轮内裁块编号或区间，V 显示各裁块视图数的最小值和最大值，U 是成功更新次数。I 是单位仿射的格网误差，R 是跨视重投影误差。TensorBoard 记录损失、误差、有效支持、学习率与跨 rank 峰值显存，且每轮首微步输出 rank 0 场景的匹配、仿射和适用的 ENU 可视化。
4. **checkpoint。** [训练入口](../scripts/phase1_match.py) 在启动时、配置的更新间隔、轮末和可处理的退出信号处提交 last.pt。写入同一目录的临时文件并同步，再原子替换。checkpoint 包含全部可训练参数、固定 Ω 权重指纹、AdamW、调度器、FP16 GradScaler、全局游标、当前轮的指标累加器和每个 rank 的 Python/NumPy/Torch/CUDA 随机状态。本机目录锁避免两个作业同时写入同一工作目录。
5. **一键恢复。** 启动时使用 --auto-resume。目录中已有 last.pt 时，从它恢复完整状态，覆盖首次运行的初始化选项。JSONL 按上次提交时保存的字节位置回滚，TensorBoard 隐藏同游标之后的未提交事件并继续写入。中途被杀时，未提交的更新按原样本和扰动重做。GPU 数、精度、训练配置、数据指纹与 Ω 权重必须匹配。更换 GPU 数或训练目标时，用独立目录与 --init-from 继承权重开启新运行。 [torchrun 的故障恢复与重启参数](https://docs.pytorch.org/docs/2.3/elastic/run.html)

## 服务器首次部署

### Python 与 GPU

已有能运行 Sat2World 的 Linux CUDA 环境时，先运行下面的导入和 GPU 检查。新建环境可以使用 Python 3.10，按本机实测的 PyTorch 2.5.1 与 CUDA 11.8 wheel 配置。这个 wheel 在验收环境包含 V100 的 sm_70 和 A100 的 sm_80。服务器应能通过 nvidia-smi 看到训练 GPU。 [PyTorch CUDA wheel 安装表](https://pytorch.org/get-started/previous-versions/#v251)

~~~bash
conda create -n sat2world-train python=3.10 pip
conda activate sat2world-train
python -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu118
python -m pip install numpy==2.0.2 Shapely==2.0.6 rasterio==1.4.2 Pillow==11.0.0 PyYAML==6.0.2 tensorboard==2.18.0
~~~

### 仓库内的 Ω 源码与本地权重

训练直接导入仓库内的 [third_party/vggt_omega](../third_party/vggt_omega)。源码取自 Ω 上游提交 48b23c8ce72c9a8fcf987f0d7f43d8e4870759f6，随 Sat2World 仓库一起部署。训练 checkpoint 会核对 Ω 源码提交与冻结权重的 SHA-256。复用本地 checkpoint 时，将仓库根目录的 weights/ 目录单独复制到目标机的 Sat2World 根目录。训练入口默认使用其中的 weights/vggt_omega_1b_512.pt。也可从官方模型页申请访问后下载同名文件并校验。 [Ω 上游源码](https://github.com/facebookresearch/vggt-omega) · [官方 1B-512 权重](https://huggingface.co/facebook/VGGT-Omega/blob/main/vggt_omega_1b_512.pt)

~~~bash
cd /data/Sat2World
sha256sum weights/vggt_omega_1b_512.pt

python - <<'PY_GPU'
import torch
from third_party.vggt_omega.models.aggregator import Aggregator
from dataset.enu_epoch_dataset import EpochENUSampler
from scripts.phase1_match import main

assert torch.cuda.is_available(), "CUDA is not visible"
assert torch.distributed.is_nccl_available(), "NCCL is not available in this PyTorch build"
print(torch.__version__, torch.version.cuda, torch.cuda.get_arch_list())
print([torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())])
PY_GPU
~~~

本次权重的 SHA-256 为 c02da418b18bb01d0392598d3f6147366bcde1bb70fd08a5e3bf7925b0667934。

### 全量数据与训练 checkpoint

训练数据单独传输，复制本机的 weights/ 时保留以下相对路径。该目录及 sat2world_weights.zip 均由 Git 忽略。

~~~text
weights/vggt_omega_1b_512.pt
weights/stage3_enu_ray_relative_normal_finetune_100ep/last.pt
~~~

数据至少要有三张有效且可构造重叠裁块的视图。每组图像、DSM 和 RPC 对应且保持原生像素网格。例如场景 0 的视图 0 目录应包含：

~~~text
Sat2World_full/scene_0/view_0/image_0_0.tif
Sat2World_full/scene_0/view_0/height_0_0.tif
Sat2World_full/scene_0/view_0/rpc_0_0.txt
~~~

在首次预检前确认正式数据的 DSM 与 RPC 高程基准一致。现有配置的 assumed_ellipsoidal_for_smoke 和 0 m 偏移来自样例。DSM 若为正高，按数据的高程基准完成转换后再训练。

从阶段一启动时只提供冻结 Ω 权重。已有阶段二或阶段三模型时，用 --init-from 把相应 last.pt 作为新运行的权重初始化。示例中的 last.pt 来自单卡阶段三的第 600 次更新。单机多卡新运行从其继承模型权重，重新初始化优化器和调度器。迁移到全量数据或更换 GPU 数时使用独立工作目录。原作业精确续跑需要原数据清单、配置、精度和 GPU 数，这类恢复使用 --auto-resume。

## 启动说明

以下命令沿用阶段三法向微调配置。首次运行用阶段三或兼容的阶段二 checkpoint 初始化。恢复时复用同一配置、输入路径、工作目录和卡数。在训练机上填入 Sat2World、全量数据、初始 checkpoint 和工作目录的实际路径。既有单卡环境能加载模型和数据时，直接使用同一个 Python 解释器。

~~~bash
cd /data/Sat2World
export OMP_NUM_THREADS=2

DATA_ROOT=/data/datasets/Sat2World_full
INIT_CHECKPOINT=weights/stage3_enu_ray_relative_normal_finetune_100ep/last.pt
RUN_DIR=/data/runs/sat2world_stage3_full
~~~

### 启动训练

以下使用当前可见设备中的 4 张 GPU。自定义 Ω 基座路径时显式传入 --omega-weights。可先用 CUDA_VISIBLE_DEVICES 选择 GPU，--nproc-per-node 的值应与所选卡数一致。

~~~bash
python -m torch.distributed.run \
  --standalone --nproc-per-node=4 --max-restarts=3 \
  -m scripts.phase1_match \
  --distributed --auto-resume --precision auto \
  --config default_configs/enu_stage3_normal_finetune_4090.yaml \
  --data-root "$DATA_ROOT" --all-scenes --crops-per-scene 2 \
  --init-from "$INIT_CHECKPOINT" \
  --workers 1 --accumulate-steps 1 --epochs 100 --work-dir "$RUN_DIR"
~~~

四卡、每卡累积 1 个场景时，完整更新包含 4 个场景，与原有单卡累积 4 相同。八卡的完整更新至少 8 个场景，应按实际全局 batch 设置累计步数和学习率。首次可加 --preflight-only 检查数据索引和场景数量，并用正式命令附加 --max-updates 2 验证设备、损失和 checkpoint。通过后去掉 --max-updates 重跑，--auto-resume 将继续正式训练。--max-updates 只限制本次运行的停止点，学习率计划仍由完整 epoch 预算决定。

### 阶段三的 H5 数据和批量前向

阶段四已用 `python -m scripts.pack_stage4_h5` 打包的数据可以直接用于阶段三。运行环境需安装 `h5py`。H5 路径要求 `--all-scenes`，原始 TIFF 根目录可以省略。启动从 H5 中读取场景索引和源文件指纹，训练用现有的切窗接口按需读取 RGB、DSM 及原始 RPC。带 `--workers` 时，每个预取进程独立以只读模式打开 H5。在线裁切、局部 ENU RPC 拟合、仿射增强和原有监督继续按每个样本执行。H5 的 `sha256` 指纹需要打包时提供 `--sha256`，默认 `stat` 使用包内记录的源文件大小和修改时间。

~~~bash
CUDA_VISIBLE_DEVICES=0 python -m scripts.phase1_match \
  --config default_configs/enu_stage3_normal_finetune_4090.yaml \
  --h5-data ./data/JAX_train.h5 --all-scenes --crops-per-scene 1 \
  --init-from "$INIT_CHECKPOINT" --auto-resume \
  --batch-size 2 --accumulate-steps 2 --workers 2 --epochs 1000 \
  --work-dir ./work_dirs/stage3_h5_batch2
~~~

`--batch-size 2` 使每卡每微步最多处理两个场景。同视图数的场景共享 Ω 编码与稠密神经解码，RPC 反投影及损失逐场景计算。`events.jsonl` 的 `batch.encoder_batch_size` 记录该场景实际参加的编码组大小。完整更新在上例中包含 4 个场景，轮尾以实际场景数归一化梯度。显式设置 `--batch-size` 时，`--accumulate-steps` 默认 1。省略 `--batch-size` 时，每卡每微步处理一个场景并沿用配置里的累积步数。TIFF 路径也可设置 `--batch-size`，用 `--data-root` 指向原始数据目录。多卡用同一入口通过 `torchrun` 启动，完整更新包含上述每卡场景数乘以 GPU 数。精确续训保留相同的 batch size、累积步数及其他训练配置。已有 checkpoint 要改用新的 batch size 时，用新工作目录和 `--init-from` 初始化。

### 训练阶段切换

| 阶段 | --config | --init-from | 工作目录 |
| --- | --- | --- | --- |
| 阶段一匹配 | default_configs/enu_stage1_full_4090.yaml | 省略 | 独立的阶段一目录 |
| 阶段二匹配与仿射 | default_configs/enu_stage2_full_4090.yaml | 阶段一目录的 last.pt | 独立的阶段二目录 |
| 阶段三匹配、仿射与三维 | default_configs/enu_stage3_full_4090.yaml | 阶段二目录的 last.pt | 独立的阶段三目录 |
| 已有阶段三权重的法向微调 | default_configs/enu_stage3_normal_finetune_4090.yaml | 阶段三目录的 last.pt | 独立的微调目录 |

同一阶段中断后继续用该阶段原命令。进入下一阶段时换用独立工作目录，在那里从第一个更新开始累积新优化器状态。匹配、仿射和三维各阶段可独立决定训练轮数。

### 中断后继续

**保留原来的 `--work-dir`，原样重跑启动命令。** `--auto-resume` 会恢复目录内现有的 `last.pt`。该命令的 --max-restarts=3 会在训练 worker 异常退出时最多自动重拉三次。整条命令退出或机器重启后，由同一条命令继续。默认每 10 次更新和每轮末存档，若需要缩短最大重做范围，可在首次训练前调整配置中的 checkpoint_interval。

### TensorBoard

~~~bash
tensorboard --logdir "$RUN_DIR/tensorboard" --host 127.0.0.1 --port 6010
~~~

从其他机器访问训练机时可用 SSH 端口转发后访问 http://127.0.0.1:6010。工作目录中的 config.json、data_manifest.json、environment.json 用来核对生效配置、场景范围和分布式运行精度。训练输出的 last.pt 使用阶段一到阶段三原有模型格式，可作为下一阶段的 --init-from。

## 启动失败排查

阶段三法向配置的文件名为 default_configs/enu_stage3_normal_finetune_4090.yaml。配置文件的存在性和格式在启动分布式通信前检查。torchrun 报 exitcode -11 表示某个进程收到了 SIGSEGV，应结合该进程更早的日志定位。其他进程收到的 SIGTERM 是退出收尾。

阶段一至三在数据索引前执行一次 CUDA all-reduce，成功时打印 `[startup] NCCL CUDA all-reduce passed`。Gloo 对象组创建成功只说明 CPU 通信已就绪。首次 CUDA all-reduce 可以触发 NCCL 通信器初始化。可在新工作目录先用 --workers 0 --max-updates 2，启动器用 --max-restarts=0，并在命令前设置 PYTHONFAULTHANDLER=1 NCCL_DEBUG=INFO。通过两次更新以后，可逐步调高预取并发，再运行完整预算。 [NCCL 官方故障排查](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/troubleshooting.html)

测速时可保持同一配置，分别用 --workers 0、2 或 4 跑相同长度的短作业。--workers 是每个 rank 的预取线程数。对比跨过首批启动和可视化后的更新中位耗时。TensorBoard 的 train/update/runtime/max_input_wait_seconds 记录一次更新内最慢 rank 等待输入的累计时间，report_sync_seconds 记录 rank 0 等待各 rank 汇总日志的时间，两项也写入 events.jsonl。开启预取后，已与 GPU 重叠的准备时间会从输入等待中消失。更新耗时包含裁块等待、前后向和同步，checkpoint 写盘发生在打印之后。

如果仍在 NCCL 初始化或参数同步处崩溃，可在同一环境运行这个独立四卡通信探针。预期每个 rank 打印 4.0。

~~~bash
PYTHONFAULTHANDLER=1 NCCL_DEBUG=INFO python -m torch.distributed.run \
  --standalone --nproc-per-node=4 --max-restarts=0 --no-python python -u -c '
import os
import torch
import torch.distributed as dist
local_rank = int(os.environ["LOCAL_RANK"])
torch.cuda.set_device(local_rank)
dist.init_process_group("nccl")
value = torch.ones(1, device=f"cuda:{local_rank}")
dist.all_reduce(value)
print(f"rank={dist.get_rank()} sum={value.item()}", flush=True)
dist.destroy_process_group()
'
~~~

如果探针失败，保留 NCCL 日志与 nvidia-smi topo -m、df -h /dev/shm、python -m torch.utils.collect_env 的输出，用于核对驱动、设备拓扑和容器配置。

同一节点的探针在 P2P 初始化附近崩溃时，可以先仅设置 `NCCL_CUMEM_ENABLE=0` 重跑以测试分配路径。若仍失败，再另外设置 `NCCL_P2P_DISABLE=1`，检查绕开 GPU 直连后是否通过。将通过探针的最小环境变量组合用于训练。禁用 P2P 可能降低跨卡通信带宽。 [NCCL 环境变量说明](https://docs.nvidia.com/deeplearning/nccl/archives/nccl_2215/user-guide/docs/env.html)

## 本次验收

- 两进程 CPU/Gloo 真正运行 DDP 前向与梯度归约。不同 rank 的分支使用情况不同，尾批只有部分 rank 有真实样本，最终参数与串行逐场景均值一致。一个 rank 注入非有限损失时，两个进程都跳过该更新。
- 在 Gloo 测试中向非主 rank 发送 SIGUSR1，完成当前更新并保存。恢复后的模型、优化器动量和学习率调度与连续运行逐项相等，CPU 测试覆盖按 rank 恢复 Python、NumPy 和 Torch 随机状态，GPU 冒烟覆盖本卡 CUDA 状态。另验证了未提交 JSONL 日志回滚。
- 本机单张 RTX 4090 D 对真实 JAX 阶段三模型执行了 FP16 启动和自动恢复，验证 GradScaler、AdamW 步数、全局游标与 TensorBoard。另以 torchrun 的 BF16 路径在第 1 次更新提交后强制终止 worker，启动器自动拉起进程，完成第 2 次更新。六个场景的日志游标连续且无重复。
- 本地另一份 data/train_tmp 含 3 个场景、51 张源影像。全场景 BF16 训练跨两次进程启动完成 2 次更新，六个组合的日志连续，最终日志字节位置与 checkpoint 一致。
- 验收机器只有一张 RTX 4090 D，真实多 GPU 的 NCCL 通信、显存和吞吐需在目标 A100 或 V100 机器上实测。回归测试中既有的自由网平差冒烟用例需要本环境缺少的 baseline.free_ba，其余测试中 59 项通过、1 项可选 TIFF 读取器用例跳过。
