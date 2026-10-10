# PRCC mAP 改进实验（2026-10-09）

## 结论

在固定 448×224、Stage-1 60 轮 / Stage-2 10 轮的配方中，关闭 TFC 后，
两个训练种子的最终原始 EMA 换衣 mAP 均提高。下表采用同一 20 身份 holdout，
每份最终 checkpoint 均已独立重新评估并精确复现保存的主指标。

| 训练 seed | TFC=1 mAP | TFC=0 mAP | 提升（百分点） |
|---|---:|---:|---:|
| 0 | 88.945283% | 90.529345% | +1.584062 |
| 1 | 89.468191% | 89.763599% | +0.295408 |
| 两种子平均 | 89.206737% | 90.146472% | +0.939735 |

结论是**同一 holdout 上两个训练种子的收益方向一致，幅度不稳定**，尚不能
声称跨身份划分或正式测试集的显著提升。该结果支持将 `tfc_weight=0.0`
作为此配方的候选；不据此改变其他数据集或项目全局默认值。下一项最有价值的
验证是保持配方不变、更换 `validation_holdout_seed`，对两个 TFC 设置重新
配对训练。正式 test 只用于配置定稿后的最终评估。

最终 checkpoint 的 BN 统计量重估未显示一致收益：无 TFC seed=1 反而下降
0.05654 个百分点，因此不采用该校准步骤。两个中断的旧 20 轮实验只作为
探索性曲线证据，不充当完整 20 轮对照。以下保留协议、复现命令及执行记录。

## 目标与协议

在不使用 test 调参的条件下提高 PRCC 换衣检索 mAP。模型固定为
`google/siglip2-so400m-patch14-384`，主指标不使用 rerank 或 flip TTA。
所有探索保持 `validation_holdout_ids=20 validation_holdout_seed=0`。
训练过程中的峰值、指定训练长度的最后一轮结果和正式 test 结果分别报告。
启用 EMA 时主 mAP 使用 EMA，`raw_mAP` 是辅助指标，不能混报。

历史依据见 [9 月实验记录](2026-09-23-prcc-stage2-overfitting.md)。

## 环境与产物

- SSH：`ssh -p 44031 root@connect.westd.seetacloud.com`。
- GPU：RTX PRO 6000 Blackwell Server Edition，97887 MiB。
- 本地数据盘：150 GiB，检查时剩余约 51 GiB。
- 网络盘：`/autodl-fs/data`，检查时剩余约 185 GiB。
- 项目：`/root/autodl-tmp/T2C-ReID`；新产物统一写入
  `/autodl-fs/data/t2c-reid-20261009`，旧 checkpoint 保留。后续独立运行的工作
  checkpoint 先写 `/root/autodl-tmp/t2c-reid-20261009/checkpoints`，训练完成后
  复制到网络盘并逐文件验证 SHA-256，避免每轮保存都受网络盘带宽限制。
- PyTorch `2.13.0+cu132`，CUDA 与原生 Rust 扩展均可加载。
- PRCC RGB 的 33698 个文件与现存 ZIP 的文件列表和大小逐项匹配。
- 核对的训练入口、训练循环、任务组装和损失组合源码哈希与本地
  `27a2c2a` 一致；远端部署没有 `.git`。

此前端口 48437 的克隆仅有 50 GiB 数据盘，多个目录内容缺失；本次不使用它。

## 第一轮：补齐中断实验

执行脚本：`scripts/experiments/run_prcc_20261009.sh`，参数为 `448-s0`
或 `392-s1`。保留各自原始的 20 轮 Stage-2 学习率日程，从原 `last.pth`
恢复模型、优化器与 EMA。原实现不恢复数据采样 RNG，续训轨迹不保证与不中断
逐位相同，结果中保留中断标记。

| 实验 | 恢复点（Stage-2） | 断点 EMA mAP | 断点 raw mAP | 状态 |
|---|---:|---:|---:|---|
| 448×224，LLRD=0.9，EMA=0.997，seed=0 | 第 7 轮（总 epoch=67） | 0.888421 | 0.899606 | 18:51 启动续训 |
| 392×196，LLRD=0.9，EMA=0.997，seed=1 | 第 5 轮（总 epoch=65） | 0.822808 | 0.883198 | 18:52 启动续训 |

运行目录（相对于新产物根目录）：

- `logs/448-s0-resume.log` 与 `logs/392-s1-resume.log`：训练完整日志。
- `logs/*-resume.pid`：本次启动的 supervisor PID；训练采用 `nohup setsid`，
  SSH 断开不会终止它。
- `configs/<run>.yaml` 与 `hydra/<run>/.hydra/`：完整参数快照。
- `checkpoints/<原运行名>-resume-20261009/`：新的 `last.pth` 与有改善时的
  `best.pth`；若没有超过原最佳值，则最佳权重仍在原 checkpoint 目录。
- `status/<run>.exit`：训练返回的退出码，`0` 表示正常完成；运行时尚不存在。

两个进程已成功恢复 Stage-2；初步显存占用分别约 20 GiB 与 17 GiB。

首轮续训验证（日志四位小数）：

| 实验 | Stage-2 epoch | EMA mAP | raw mAP | triplet 有效比例 |
|---|---:|---:|---:|---:|
| 448 seed=0 | 8 | 0.8917 | 0.8897 | 0.1509 |
| 448 seed=0 | 9 | 0.8926 | 0.8883 | 0.1053 |
| 448 seed=0 | 10 | 0.8911 | 0.8883 | 0.0793 |
| 448 seed=0 | 11 | 0.8871 | 0.8770 | 0.0589 |
| 448 seed=0 | 12 | 0.8814 | 0.8735 | 0.0532 |
| 392 seed=1 | 6 | 0.8621 | 0.8917 | 0.3640 |
| 392 seed=1 | 7 | 0.8867 | 0.8960 | 0.2355 |
| 392 seed=1 | 8 | 0.8962 | 0.8984 | 0.1628 |
| 392 seed=1 | 9 | 0.8973 | 0.8840 | 0.1120 |
| 392 seed=1 | 10 | 0.8917 | 0.8751 | 0.0775 |
| 392 seed=1 | 11 | 0.8858 | 0.8793 | 0.0680 |
| 392 seed=1 | 12 | 0.8779 | 0.8600 | 0.0587 |

448 第 9 轮的 EMA 比断点提高约 0.42 个百分点，但这仍是同一运行的曲线，不能当作
独立重复验证。观察到两个进程的 checkpoint 网络写入耗时数分钟，因此第二轮
改用本地工作目录，训练和评估算法保持不变。

第 8 轮的新 `last.pth` 已成功读回：EMA mAP 为 `0.8917119119668179`，
raw mAP 为 `0.8897189819580363`，EMA 累计更新 1952 次，优化器状态包含
453 个参数条目。运行环境、源码 SHA-256、配置和阶段日志同时备份到本地
`runs/experiments/20261009/`（忽略目录）。清单内全部 Python/Rust 源码哈希一致。

392 seed=1 的 raw 峰值已达 0.8960，高于 392 seed=0 的 0.8866，并接近
448 seed=0 的 0.8996。因此 9 月对高分辨率收益的判断仍须配对种子验证，
不能把两个 seed=0 运行的差值直接当成稳定效果。

### 探索性续训的停止条件（第 11 轮后确定）

448 已连续两轮低于峰值。为避免把算力耗在旧配置明显下降的尾段，接下来的
两轮旧 20-epoch 日程续训采用自适应停止规则：EMA 连续三次验证低于此前峰值、
最新值至少低 0.005，且最新 `triplet_active_fraction < 0.1` 时，在 checkpoint
写完并验证可读之后停止。停止前不修改原学习率日程。此规则是看到部分曲线后
作出的算力分配决策，不能声称预注册，也不能把提前停止的末轮冒充 20 轮最终值。
旧运行只用于峰值、退化与种子差异分析；新建的 10 轮对照完整跑完，仍只以
各自最终轮指标进行主比较。

19:54，448 seed=0 满足上述条件，已停止本次独立进程组。停止前确认没有
checkpoint 写入句柄，并以 `torch.load(weights_only=True, mmap=True)` 读回
`last.pth`（总 epoch=72，EMA mAP `0.881413149775365`）与 `best.pth`
（总 epoch=69，EMA mAP `0.8926379047168133`）。两文件各为 9695646741
字节。原因、信号、PID、末三轮指标和完整 checkpoint 指标记录在
`status/prcc-cos-lr2e6-e20-448-lld09-ema997-s0-resume-20261009.stopped.json`。
这是主动截短的探索实验，不是训练失败，也不是 20 轮最终结果。

20:21，392 seed=1 同样满足停止条件，等待 `last.pth` 写入句柄关闭后挂起训练，
读回两个 checkpoint 并停止独立进程组。最佳为 Stage-2 第 9 轮，EMA mAP
`0.8972768233669008`；末轮为第 12 轮，EMA mAP `0.8779076255549295`。
停止记录为 `status/prcc-cos-lr2e6-e20-lld09-ema997-s1-resume-20261009.stopped.json`。
两条旧续训均在第 9 轮达到本次恢复后的 EMA 峰值，之后至第 12 轮连续下降，
支持继续检验短日程假设；不同分辨率和种子的运行仍不能互相替代配对对照。

## 第二轮：预先确定的短日程对照

在查看这组结果前确定如下对照，使用现有配置能力，不修改训练模型实现。
先运行 seed=0；候选收益再以 seed=1 复核。Stage-1 均从头训练 60 轮，
不将已训练的 Stage-2 权重冒充独立实验初始化。

| 脚本参数 | Stage-2 总轮数 | TFC 权重 | 其余设置 |
|---|---:|---:|---|
| `448-e10-s0` / `448-e10-s1` | 10 | 1.0 | 448×224、LLRD=0.9、EMA=0.997、图像 LR=2e-6、cosine triplet |
| `448-e10-notfc-s0` / `448-e10-notfc-s1` | 10 | 0.0 | 与对应种子的上一行完全一致 |

假设：较早退火可以减少峰值后的泛化下降；关闭 TFC 的单变量对照能判断该项
在当前配置中帮助还是妨碍最终 mAP。主要比较各自最后一轮的 EMA mAP，
同时记录 raw、image-only 和过程峰值；不在看到结果后改换主指标。

`scripts/experiments/summarize_prcc.py` 从完整日志提取每轮验证值，并输出 JSON。
日志保留四位小数；需要精确数值时读取对应 checkpoint 的 `metrics`。

可移植复现命令如下；使用独立且不存在的 checkpoint 目录。对照组仅改为
`tfc_weight=1.0` 并更换保存目录；第二个训练种子仅改 `seed=1` 和保存目录。
完整审计仍以产物中的配置快照为准。

```bash
uv run --frozen train \
  seed=0 resume=null stage1_epochs=60 epochs=10 \
  image_height=448 image_width=224 \
  triplet_metric=cosine image_encoder_lr=0.000002 \
  image_encoder_layer_decay=0.9 model_ema_decay=0.997 tfc_weight=0.0 \
  validation_interval=1 validation_holdout_ids=20 validation_holdout_seed=0 \
  run_name=prcc-448-e10-notfc-s0 \
  checkpoint_dir=checkpoints/prcc-448-e10-notfc-s0
```

这项对照识别的是上述固定配方中 TFC 开关的影响，不能单独证明分辨率或
10 轮日程的因果收益。两个训练种子使用同一组 holdout 身份，也不构成不同
身份划分上的泛化检验；正式 test 指标尚未测量。

`448-e10-s0` 于 19:02 从头启动；`448-e10-notfc-s0` 排队等待它成功完成及归档，
避免继续增加同时训练的进程数。队列脚本 `after_prcc_run.sh` 同时检查前驱进程和
退出记录，前驱失败时不会自动启动下一项。实际启动脚本、日志、参数和退出状态
均保存在产物根目录。

19:54 旧 448 续训提前停止后，将无 TFC 对照从等待队列提前启动，复用释放的
训练名额；取消原队列以防重复启动。原队列日志保留并追加启动原因。两项短
日程的参数、初始化方式和完整 10 轮承诺不变。

20:22，确认 392 续训进程退出后，启动 `448-e10-s1`（supervisor PID=9082），
从头训练 Stage-1 60 轮及 Stage-2 10 轮。工作 checkpoint 使用系统盘目录
`/root/t2c-reid-20261009/checkpoints/`，启动前验证可用空间不少于 27 GiB。
其余参数保持该组预定设置，最终仍归档到网络盘。现在并行运行的是含 TFC
seed=0、无 TFC seed=0、含 TFC seed=1；无 TFC seed=1 尚未启动。

### 固定终点结果

| 配置 | seed | Stage-2 终点 | EMA mAP | raw mAP | 状态 |
|---|---:|---:|---:|---:|---|
| 448、10 轮、TFC=1 | 0 | 10 | 0.8894528323 | 0.8875601893 | 训练与归档退出码均为 0 |
| 448、10 轮、TFC=0 | 0 | 10 | 0.9052934480 | 0.9056560925 | 训练与归档退出码均为 0 |
| 448、10 轮、TFC=1 | 1 | 10 | 0.8946819093 | 0.8927913012 | 训练与归档退出码均为 0 |
| 448、10 轮、TFC=0 | 1 | 10 | 0.8976359938 | 0.8999842359 | 训练与归档退出码均为 0 |

已完成运行的精确值取自最终 checkpoint 并由独立验证复现。含 TFC seed=0 的过程
峰值为第 9 轮 0.8899，主比较仍使用最后一轮 0.8895。无 TFC seed=0 第 7 轮
为 0.9011，同轮含 TFC 为 0.8845，这是候选收益信号，尚非终点或跨种子结论。
无 TFC seed=1 已完成最终配对复核。原有实验权重保留。

21:28 开始对含 TFC seed=0 的最终 `last.pth` 进行同一 BN 校准诊断，输出
`ema-bn-448-e10-s0-final.json` 及同名日志。此结果独立于上表的原始 EMA
主比较，不改写原 checkpoint，也不在看到校准结果后替换预定主指标。

seed=0 固定终点配对结果：关闭 TFC 后原始 EMA mAP 提升
**1.584062 个百分点**。`scripts/experiments/summarize_tfc_pair.py` 读取两份
第 70 总 epoch 的 Stage-2 checkpoint，验证均为 schema 3 的 PRCC holdout，
且完整 checkpoint 元数据的唯一差异是 `tfc_weight: 1.0 → 0.0`。结果保存为
`tfc-pair-s0-final.json`。结合全部 60 轮 Stage-1 日志一致与完整配置核对，
这是同种子、同日程的单变量终点比较，不混用过程峰值或 BN 校准后的指标。
该项在 seed=1 完成之前只支持单种子结论。完整配对结果见本记录开头。

21:34:53，含 TFC seed=0 的最终归档及逐文件 SHA-256 检查完成，整体退出码
为 0。21:39 再次核对源、目标与清单一致后，只移除本次工作目录中的
`best.pth` 和 `last.pth`，释放约 18 GiB 逻辑文件空间。完整记录为
`status/prcc-cos-lr2e6-448-e10-s0-lld09-ema997-20261009.local-cleanup.json`，
正式权重保留在产物根目录的 `checkpoints/<run>/`，Stage-1 位于前述归档目录。
最终 `last.pth` SHA-256 为
`e2ac8ec9791b3148a5f266ecfb48234e5e89f501b62573474a8cfd21dcbc934f`。

21:42，空间检查通过后启动无 TFC seed=1（supervisor PID=12892）。从头训练
Stage-1 60 轮及 Stage-2 10 轮，工作目录使用
`/root/autodl-tmp/t2c-reid-20261009/checkpoints/`。完整命令、配置与日志分别位于
`logs/448-e10-notfc-s1.log`、`configs/<run>.yaml` 和对应 Hydra 目录。
本次比较仍以两个种子各自第 10 轮的原始 EMA mAP 为准。

21:50:20，无 TFC seed=0 的归档完成，`best.pth` 与 `last.pth` 均通过
SHA-256 检查，整体退出码为 0。其最佳和末轮均为第 10 轮；网络盘路径为
`checkpoints/prcc-cos-lr2e6-448-e10-notfc-s0-lld09-ema997-20261009/`，本地
当时工作副本仍保留、seed=1 两组尚在训练；后续完成情况见下文。

22:25，含 TFC seed=1 完成固定第 10 轮，最终原始 EMA mAP 为
`0.8946819093173538`，raw mAP 为 `0.892791301173477`，训练退出码为 0。
22:32:35，`best.pth` 与 `last.pth` 的网络盘归档和 SHA-256 校验均通过，
整体退出码为 0。此时无 TFC seed=1 尚在训练。

22:57 确认无 TFC seed=1 训练退出码为 0；随后以最终 checkpoint 完成配对
元数据核验，结果写入 `tfc-pair-s1-final.json`。其 EMA mAP 比同种子基线提高
`0.0029540844449726933`，即 **0.295408 个百分点**。独立重新加载模型的
验证精确复现 `0.8976359937623265`，且该运行原始权重的 raw mAP 也高于
对应基线。两个种子的原始 EMA 平均增益为 **0.939735 个百分点**。

23:09:49，无 TFC seed=1 的 `best.pth`、`last.pth` 网络盘归档与逐文件
SHA-256 校验均通过，整体退出码为 0。至此四组独立训练的训练退出码和
归档退出码均为 0；最终主指标均已通过独立模型加载复现。每组 Stage-1
权重也已单独归档、校验并读回验证，位置由 `stage1-location.json` 记录。
正式 Stage-2 权重统一位于产物根目录 `checkpoints/<run>/`，SHA-256 清单
位于 `configs/<run>.sha256`。本地备份保存配置、日志、指标与状态清单，
大体积权重保留在远端。结束时数据盘空余约 33 GiB，网络盘空余约 60 GiB。

启动辅助脚本通过 Bash 语法检查；日志汇总脚本通过 Ruff 检查与格式化，并已用
历史日志核对峰值、最后一轮和恢复后的 epoch 编号。未改动模型或损失代码。

迁移后环境运行 `CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
HF_HUB_OFFLINE=1 uv run --frozen --no-sync python -m unittest discover -s tests`：
339 项测试完成，跳过 1 项，结果 OK。完整输出为产物根目录的
`verification.log`，已备份到本地；CPU 测试不代替 GPU 实训验证。

后续新运行设置 `TQDM_DISABLE=1`，避免逐批进度条对网络日志的高频小写入。
已查看安装的 tqdm 实现并验证：禁用进度条后 `progress.write` 仍输出完整
epoch 指标，日志汇总不受影响。此选项只改变显示，不改变采样、训练或验证。
运行中的 shell 脚本采用新文件上传后原子替换，避免修改正在读取的脚本 inode。

配置审计 `pair-config-audit.json` 确认 seed=0 两组除了 `run_name`、
`checkpoint_dir` 和 `tfc_weight` 外无其他配置差异。20:37 核对完毕：两组全部
60 轮 Stage-1 损失在日志四位小数精度下完全相同；这只是初始化及采样的合理性检查，
不代表已证明张量级确定性。

seed=1 的 `pair-config-audit-s1.json` 也确认训练 seed 均为 1，除运行名、
保存目录和 TFC 权重外无配置差异。22:20 完整核验通过：全部 60 轮 Stage-1
的日志损失完全一致。该组随后完成训练，最终指标见固定终点表。

新增最终配对汇总脚本通过 Ruff、compileall 和 CLI help 检查，且已使用上述
两份真实最终 checkpoint 完成一次成功的元数据与指标核验。未改动核心模型、
损失或数据解析代码。

### 本次运行的存储调整

实测部分 9695646741 字节 checkpoint 的 `stat` 分配块数为 24145920
（每块 512 字节），磁盘预算不能只按文件逻辑大小估算。20:09 已将本次含
TFC seed=0 完成的 `stage1_last.pth` 归档至产物根目录的
`stage1-checkpoints/prcc-cos-lr2e6-448-e10-s0-lld09-ema997-20261009/`。
源与目标 SHA-256 一致，且目标可读回为 Stage-1 epoch=60 后，才移除本次
产生的本地副本。工作 checkpoint 目录内 `stage1-location.json` 保存完整路径、
字节数和 SHA-256；它会随最终 Stage-2 产物归档。原有 9 月实验文件未移动。

该 Stage-1 文件为 4557525661 字节，SHA-256：
`fee36c16bf97d4e2a25e1864efe3be1691c906b651e8d55b57d780042297a2c2`。
操作后数据盘空余约 26 GiB。后续独立运行也可通过 `T2C_CHECKPOINT_ROOT`
指定工作盘，最终仍复制到统一网络盘目录并校验，不改变训练参数。

20:38，无 TFC seed=0 的 Stage-1 权重也按同样流程归档至
`stage1-checkpoints/prcc-cos-lr2e6-448-e10-notfc-s0-lld09-ema997-20261009/`，
验证源与目标一致、读回为 Stage-1 epoch=60 后移除本地副本，并保存
`stage1-location.json`。文件为 4557525661 字节，SHA-256：
`330d19823869f36722cca0c64a48866051bd3dda1fb0ff8df7ceb685dbf30e84`。

21:09，含 TFC seed=1 的 Stage-1 权重也完成相同校验并归档至
`stage1-checkpoints/prcc-cos-lr2e6-448-e10-s1-lld09-ema997-20261009/`。
文件为 4557525661 字节，SHA-256：
`08b9dbddf2508fb7e42a4e3770b7e52e0dab848c8dc06380c412c8906a2be179`。
仅移除本次在系统盘产生且已校验归档的本地副本，保留位置清单。

22:23 已确认无 TFC seed=1 的 Stage-1 权重归档并校验完成，位置为
`stage1-checkpoints/prcc-cos-lr2e6-448-e10-notfc-s1-lld09-ema997-20261009/`。
文件为 4557525661 字节，SHA-256：
`42a99c976187a5143cf53a299fd0ece3560ce51bccb85f13f9430c0e729d57f0`。
本地副本只在哈希一致且目标读回为 Stage-1 epoch=60 后移除，位置清单保留。

22:39:32，再次逐文件校验无 TFC seed=0 的本地工作副本、网络归档和保存的
SHA-256 清单一致后，移除本次产生的本地 `best.pth`、`last.pth` 重复副本。
网络盘权重与 Stage-1 位置清单保留，原有 9 月文件未改动。操作记录为
`status/prcc-cos-lr2e6-448-e10-notfc-s0-lld09-ema997-20261009.local-cleanup.json`。
最终 `last.pth` 的 SHA-256 为
`03772c6f5b3b0bf37aba4ff939e919c4a0d25d4785a034b460ddba19e9b38c48`。

## 后续研究

已完成独立的 10 轮 TFC 对照及第二个训练种子复核。下一步优先更换 holdout
身份，对 TFC 开关作同配置的配对复核；当前 0.2954–1.5841 个百分点的范围
提示收益仍受随机性影响。之后可单独检验 anchor alignment、分辨率或训练
日程，但本次没有完成这些变量的因果对照。正式 test 仅在配置定稿后进行，
不作为调参反馈。

## 附加诊断：EMA 的 BNNeck 统计量

当前 EMA 同时平均权重和 BN 浮点 buffer。为检验统计量与 EMA 特征是否匹配，
使用 `scripts/experiments/diagnose_ema_bn.py` 对保留的 448 seed=0 第 7 轮
checkpoint 做独立诊断。这个假设在查看校准后结果前提出。

诊断先按原配置复现原 EMA mAP，再用 EMA 视觉塔提取 **130 个训练身份**的
确定性 eval-transform 特征，按原 PK 采样方式组成批次，以安装的 PyTorch
`torch.optim.swa_utils.update_bn` 重估 BNNeck 的 mean/variance。仅把这两个
统计量写入诊断进程内的 EMA shadow，然后重复 holdout 验证。固定校准采样
seed=0；没有使用 holdout 图像拟合统计量，也不读取 test split。

原 checkpoint 文件不改写；原始权重的 raw mAP 在校准前后必须保持一致。
输出为产物根目录下 `ema-bn-448-s0-e7.json` 和同名 `.log`。若有提升，再进行
其他 checkpoint/seed 的复核；单次诊断不直接变更默认推理协议。

参考的是当前安装的 PyTorch `optim/swa_utils.py` 文档和实现：其同时提供
平均 buffer 和使用训练数据重新估计 BN 统计量两种方式，需要实测选择。

448 seed=0 第 7 轮结果：

| 指标 | 原 EMA 统计量 | 训练集重估统计量 |
|---|---:|---:|
| EMA mAP | 0.88855608 | 0.89071378 |
| EMA Rank-1 | 0.88369441 | 0.88825542 |
| EMA image-only mAP | 0.88916938 | 0.89139089 |
| raw mAP（不应变化） | 0.89971942 | 0.89971942 |

同进程配对增益为 **0.21577 个百分点**。原 checkpoint 记录 mAP 为
0.88842101，本机重算为 0.88855608，相差约 0.01351 个百分点；校准收益使用
本机重算的前后配对差值，不混用历史数值。BN mean 的 L2 改变量约 0.7079，
variance 的平均比值约 0.9752。尚不能据此判定稳定收益，下一项复核为
392 seed=1 的原第 5 轮断点，保持同一校准方式和采样 seed。

392 seed=1 第 5 轮复核完成：原 EMA mAP `0.8228449934`，重估后
`0.8237797878`，同进程增益 **0.09348 个百分点**；raw mAP 前后均为
`0.8832876753`。两份断点方向一致，但分辨率和 epoch 不同，且效果很小，
不等同于同一最终训练配置的跨种子验证，也不能解释此时 EMA 与 raw 的
约 6 个百分点差距。因此保留为候选校准方法，优先完成短日程与 TFC 对照。

短日程含 TFC seed=0 的最终第 10 轮诊断完成：原 EMA mAP
`0.8894528322634413`，与该 checkpoint 的保存值完全一致；训练集重估后为
`0.890369199996434`，提升 **0.09164 个百分点**。raw mAP 前后均为
`0.887560189343957`，mean 的 L2 改变量为 `0.5700858831`，variance
平均比值为 `0.9791849852`。输出为 `ema-bn-448-e10-s0-final.json`。
当时尚缺同一最终配置的 seed=1 校准复核，因此没有改变默认推理协议或
原始 EMA 主比较；后续复核见下文。

无 TFC seed=0 的最终第 10 轮也已独立复现原指标：EMA mAP
`0.9052934480442937`，与 checkpoint 保存值完全一致；训练集 BN 校准后为
`0.9060428143797408`，增益 **0.07494 个百分点**。raw mAP 前后均为
`0.9056560925009091`。原始 Rank-1 为 `0.9110604333`，校准后为
`0.9133409350`。输出为 `ema-bn-448-e10-notfc-s0-final.json`。
这是额外诊断，主配对提升仍为未校准模型间的 1.584062 个百分点。

含 TFC seed=1 的最终第 10 轮也已独立复现原指标：EMA mAP
`0.8946819093173538`，与 checkpoint 保存值完全一致；训练集 BN 校准后为
`0.8947368472517832`，仅增加 **0.00549 个百分点**。raw mAP 前后均为
`0.892791301173477`。输出为 `ema-bn-448-e10-s1-final.json`。
这使含 TFC 最终配置的两个训练种子均完成校准诊断，但增益很小，继续保留
原始 EMA 为主协议，不把校准结果混入 TFC 配对比较。

无 TFC seed=1 的最终第 10 轮独立复核完成：原 EMA mAP
`0.8976359937623265`，精确复现 checkpoint 保存值；BN 校准后为
`0.8970706005266588`，**下降 0.05654 个百分点**。raw mAP 前后均为
`0.8999842359341771`。输出为 `ema-bn-448-e10-notfc-s1-final.json`。
因此 BN 校准在最终模型上的增益方向并不一致，不纳入候选推理流程；原始
checkpoint 均未修改，也没有导出或发布校准后的权重。
