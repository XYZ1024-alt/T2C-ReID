# TFC 保留与修正实验（2026-10-09）

## 最终结论与完成核验（10 月 10 日）

**三组对照、第二训练种子和新 holdout 配对复核均已完成并独立复算。**
后文保留按时间追加的运行记录；其中“尚未启动”等早期描述不代表当前状态。

原 holdout 上的直接干预证据支持 **当前整体 TFC 约束强度不合适**：完整
TFC 在两个训练种子上均早期领先、后期落后。保留全部结构并将权重从 1 降到
0.2，可以消除该划分上的负面净贡献；但新 holdout 上仍落后无 TFC。

| 配对（固定第 10 轮原始 EMA） | 无 TFC mAP | weak（0.2）mAP | weak 差值（百分点） |
|---|---:|---:|---:|
| 训练 seed=0、holdout seed=0 | 0.9052934480442937 | 0.9071781189470214 | +0.188467 |
| 训练 seed=1、holdout seed=0 | 0.8976359937623265 | 0.9026414184908890 | +0.500542 |
| 训练 seed=0、holdout seed=1 | 0.8689918653297853 | 0.8627207004297557 | **−0.627116** |

因此 **固定降权到 0.2 尚不是跨划分稳定的修复**。新 holdout 上 raw mAP 也
下降 0.815423 个百分点；弱权重组前三轮领先、从第四轮开始落后。不能继续
把原 holdout 的两个正收益推广为通用提升，也不将不同 holdout 混合求均值
以掩盖这次负结果。该结果不证明所有权重或所有 TFC 设计都无效。

直接跨模态项及其对齐路径有贡献，但不是单独足以解决问题的因素：删除该项
或将它移到 BNNeck 前，都只能挽回部分差距。局部梯度诊断没有发现持续强烈
的总体反向梯度；文本原型也没有表现为身份区分完全塌缩。不能仅凭 loss
数值大、文本方向偏置或转移矩阵偏好，就把其中一项定为全部 mAP 损失的原因。

跨相机目标另有明确的局部问题：正样本只在分子加权、分母不加权，导致部分
低权重正匹配的分数偏导为正。该行为已在两个训练种子的真实训练图像上复现，
但它造成多少 mAP 损失尚未通过单独训练干预量化。分子与分母一致加权可以
消除这一分数偏导问题；目前仅完成解析和数值验证，不能称为已验证的 mAP 修复。

| 目标要求 | 当前证据 | 状态或边界 |
|---|---|---|
| 三组固定终点对照 | restart 目录的三份 `*-final-comparison.json`、独立复算与退出记录 | 完成，EMA/raw 复算差值均为 0 |
| 公平起点与配置 | 三组 Stage-1 模型审查、完整配置审查和 checkpoint 元数据差异 | 完成；模型相等不等于完整 RNG 状态相等 |
| 区分强度、直接项与对齐路径 | 三组干预、初始化/末轮配对梯度、weak 末轮梯度 | 完成；不支持对子项 mAP 损失作加法分摊 |
| 训练动态与机制审查 | 两种子曲线、原型统计、真实图像分数梯度 | 完成限定范围的诊断，不是整个训练过程的梯度测量 |
| 关键结果跨训练种子复核 | followup 的 `weak-s1-h0-evidence-audit.json` | 完成，同一 holdout 两种子均正收益 |
| 新 holdout 配对复核 | `holdout1-pair-evidence-audit.json`、两份独立复算、模型及元数据比较 | 完成；负结果保留，1800 个 Stage-1 张量完全相同 |
| 保留 TFC 的建议 | 一致加权目标的解析建议与下文后续方案 | 已形成；新目标尚无训练收益证据 |
| 不用 test 调参与保存产物 | holdout 身份审查、配置、命令、源码快照、`retained-artifacts-audit.json` | 完成；六次新实验及四组旧基线的权重均在 |
| 代码与操作核验 | `final-unittest-result.json`、`final-cli-compile-checks.json` | 当前工作区 342 项测试全部通过，编译与 CLI 检查通过 |

推荐下一步保留双原型、文本融合和有向相机转移矩阵，单独检验跨相机目标的
分子/分母一致加权修正，在相同权重下与当前实现作配对对照。该修正从解析上
消除“单独降低某个正匹配分数反而降低损失”的行为，但 mAP 收益必须重新训练
验证。后期降低约束的调度也是可检验假设；应与目标函数修改分开比较，避免
同时改动后无法归因。当前未追加新训练，不再扫描权重或重选 holdout。

仍不能量化局部中心、全局中心和跨相机项各自造成多少 mAP 变化；也没有验证
更长训练、多数据集或测试集上的泛化。这些是不确定性边界，不是本轮已完成
对照的遗漏。当前诊断与建议交付完成，稳定提升 mAP 仍需后续修正实验。

本轮证据一致性检查保存为 restart 目录的 `three-controls-evidence-audit.json`，
其中“目标未完成”记录的是当时复核尚未结束的状态；最终以 followup 目录的
`goal-completion-audit.json` 为准。诊断原始批次、汇总计数与解析探针另经
`diagnostic-evidence-audit.json` 核对，源码中的 TFC 实现与原 control 归档相同。
control/pre-neck 源码归档已另备份至本地
`runs/experiments/20261009-tfc-rescue/source-snapshots.tar.gz`，其 SHA-256
`18a1b37c34f94f154ef417b6d3a5a979f695109d8f3be7ace140a62d46a3bec4`
与远端归档记录相同；检查可读取全部 167 个归档条目，没有重新生成源码快照。

## 目标与预定比较

上一轮关闭 TFC 在固定 PRCC holdout 上提升了两个训练种子的最终 mAP，但
不能据此判断整个 TFC 思路无效。本轮保留 TFC 的研究主线，依次检验约束
强度、直接跨模态子项与对齐空间。不得据此预先宣称改进成功。

使用与上一轮相同的 448×224、图像 LR=2e-6、LLRD=0.9、EMA=0.997、
cosine triplet、Stage-1 60 轮和 Stage-2 10 轮。训练 seed=0，
`validation_holdout_ids=20 validation_holdout_seed=0`，主指标为最终第 10 轮
原始 EMA 换衣 mAP；不使用 test、rerank、翻转增强或 BN 统计量重估。
所有组均从头训练，不能将旧 Stage-2 checkpoint 续训当作同初始化对照。

| 组名 | 改动 | 目的 |
|---|---|---|
| weak | `tfc_weight=0.2` | 检验完整 TFC 是否约束过强 |
| no-cross-modal | 直接跨模态权重归零，并补偿归一化 | 隔离直接跨模态子项的贡献 |
| pre-neck | `tfc_cross_modal_space=pre_neck` | 直接图文对齐移至 BNNeck 前 |

no-cross-modal 设置 `tfc_cross_modal_weight=0`、`tfc_weight=2.1/2.6`、
`tfc_transfer_reg_weight=0.01*2.6/2.1`。这样其余三个主子项有效系数仍为
`1/2.6, 1/2.6, 0.1/2.6`，transfer KL 系数仍为 `0.01`；不是简单地删除
一个权重后让其他约束被动增强。文本仍用于双原型融合，未取消全部跨模态机制。

pre-neck 只改变直接图文 cosine distance 的视觉输入。视觉原型、融合检索、
局部/全局中心约束和跨相机对比仍在原有 BNNeck 后空间。测试必须验证中心
及其他损失不变、直接跨模态梯度仍到达视觉输入而不直接经过 BNNeck。
新增配置进入训练与 checkpoint 元数据，禁止在不同对齐空间间静默续训。

机制解释的限制：pre-neck 同时改变特征坐标、直接跨模态项经过 BNNeck 的
梯度路径及其有效梯度尺度。即使它优于 post-neck，也只能先归因为这一整套
对齐路径的改变；不能仅凭该对照把收益唯一归因于均值/空间差异。若该组
有效，需结合相同模型状态下的分项梯度尺度与 no-cross-modal/weak 对照解释。

seed=0 的参考固定终点：旧完整 TFC 为 `0.8894528322634413`；无 TFC 为
`0.9052934480442937`。以超过无 TFC 基线作为候选通过筛选的标准，不能只
超过旧完整 TFC 就声称挽救成功。候选随后需训练 seed=1 及新 holdout 配对
复核。以下先记录预定方案，再按时间追加结果；最新复核状态见下文。

## 运行与产物

- 机器：`root@connect.westd.seetacloud.com:44031`。
- 产物：`/autodl-fs/data/t2c-tfc-rescue-20261009`。
- 脚本：`scripts/experiments/run_tfc_rescue.py`。
- 源码快照：`/root/autodl-tmp/tfc-rescue-sources/control` 和 `pre-neck`。
  前两组使用未修改模型源码的 control 快照；第三组使用经测试的 pre-neck
  快照。共享既有 uv 环境与只读数据，通过独立 PYTHONPATH 加载对应源码。
- 工作 checkpoint：weak 与 pre-neck 使用
  `/root/autodl-tmp/tfc-rescue-checkpoints`；no-cross-modal 使用
  `/root/tfc-rescue-checkpoints`。
- 三组通过独立会话运行，SSH 断开不终止训练。pre-neck 等待 weak 完成训练、
  归档并释放工作空间后自动启动；前驱失败则不启动。
- 日志、完整配置、命令、退出记录均保存。新实验预定只归档
  `stage1_last.pth` 与 `last.pth`，逐文件验证源与归档 SHA-256 一致后，才清理
  本次工作 checkpoint。临时 `best.pth` 不作为终点结果，也不永久归档。
  既有实验的唯一权重不删除。
- `.train.exit=0` 只表示训练成功；`.exit=0` 才表示训练和归档全部成功。

10 月 10 日 00:14 检查到系统盘实际使用率达到 98%，只剩约 817 MiB。
对 no-cross-modal 训练进程临时发送 SIGSTOP，校验其已经完成的 Stage-1
epoch=60 checkpoint 后，将它复制到
`stage1-offload/prcc-448-e10-tfc-no-cross-modal-s0/stage1_last.pth`。
源、目标 SHA-256 一致且源文件未变化后，原路径原子替换为指向归档的链接，
随后向同一进程发送 SIGCONT；没有重新初始化、恢复训练断点或修改训练参数。
00:17:50 转存完成，系统盘可用空间恢复至约 11 GiB。原始权重得以保留，
最终归档程序仍可通过原路径读取文件。转存文件为 4557525661 字节，SHA-256：
`65086a6f51ae38ae4d28f4e5ff0a1db424f62901d46969656ef2cefdcd1a1994`。
完整记录为 `status/prcc-448-e10-tfc-no-cross-modal-s0.stage1-offload.json`。

## 结果

启动核验：weak supervisor PID=18901、训练 PID=18975；no-cross-modal
supervisor PID=19318、训练 PID=19392。已分别输出到 Stage-1 第 14、13 轮，
相同轮次的损失一致。pre-neck supervisor PID=20016，等待 weak 的整体
`.exit=0` 后自动启动。以上 PID 仅为启动时记录，不替代实时进程检查。

本地全套离线测试共 342 项，跳过 1 项，结果 OK；远端针对性测试 63 项
全部通过。Ruff、compileall、Hydra 配置组合及 diff 空白检查通过。
测试覆盖原型和其他损失不变、直接跨模态梯度经过视觉输入但绕过 BNNeck、
配置进入实际 job，以及拒绝不同/缺失对齐空间的 checkpoint。

首次启动时尚无最终 mAP；关机中断及重新启动后的结果见下文。

10 月 10 日，两组都完成 60 轮 Stage-1。`control-audit.json` 核验完整配置
仅含预定参数差异，且两个新运行的全部 60 轮 Stage-1 日志损失均与旧完整
TFC seed=0 基线一致。日志只有四位小数，这不是张量级确定性的证明。
Stage-2 第 1 轮的 EMA mAP 分别为 weak `0.4434`、no-cross-modal
`0.4719`；此处仅记录训练正常推进，不用首轮差值替代第 10 轮终点比较。

## 用户中断（2026-10-10 00:30 左右）

用户要求停止全部任务并关闭 AutoDL。Goal 已置为 `paused`；向 weak、
no-cross-modal 和待启动 pre-neck 的完整进程组发送 SIGTERM，随后执行了
实例提供的 `/usr/bin/shutdown`。关机前 GPU 查询已无计算进程。
两组最后已观察到的完整日志均为 Stage-2 第 4/10 轮，pre-neck 尚未启动。
现有日志、配置和此前归档保留；此次中断没有完成三组最终权重的归档校验。
下次恢复前必须检查工作目录 checkpoint 完整性和 epoch，不能把第 4 轮
指标视为原计划第 10 轮结果，也不能假设中断时正在写入的权重可用。
数据盘旧 no-TFC seed=1 重复权重清理在关机前仅确认 `best.pth` 双份 SHA
校验通过，整个清理任务是否完成尚未验证，恢复时以 cleanup 记录和文件为准。

## 重新启动（2026-10-10 13:48 起）

用户将 Goal 恢复为 active，SSH 实测实例已开机，未发现残留训练。
中断权重审计 `interruption-audit-20261010.json` 成功以 `weights_only=True`
加载两组的 last/best，并记录各自 SHA-256、配置元数据及指标：weak 实际
保存至总 epoch=65（Stage-2 第 5 轮，EMA mAP=0.8524956687），
no-cross-modal 至 epoch=64（第 4 轮，EMA mAP=0.8117700230）。
这修正了关机时仅观察到第 4 轮日志的进度；它们均不是第 10 轮终点。
审计证明 checkpoint 可解析，不等同于逐张量数值或完整恢复测试。

审查 `scripts/train.py`、`loops.py` 和 `Stage2AuxiliaryState` 确认现有断点
保存模型、optimizer、precision/GradScaler、EMA，却没有 Python/Torch
随机数状态；PK sampler 使用 Python `random`。直接续训不能假设保持原有
随机采样序列。为保留预定同初始化对照，旧中断权重原样保留，三组均重新
从 Stage-1 开始；没有把中断续训结果混入固定终点表。

旧 no-TFC seed=1 工作目录中的 best/last 已重新完成源与归档双份 SHA-256
校验后释放，归档权重不变。清理记录位于旧产物目录
`status/prcc-cos-lr2e6-448-e10-notfc-s1-lld09-ema997-20261009.local-cleanup.json`。
此后数据盘可用约 29 GiB，网络盘约 56 GiB。

新产物目录为 `/autodl-fs/data/t2c-tfc-restart-20261010`，工作目录为
`/root/autodl-tmp/tfc-restart-checkpoints`。复用已经验证的原始 control/pre-neck
源码快照及未改动的实验 runner。顺序为 pre-neck → weak → no-cross-modal，
后继等待前驱训练、归档校验及工作文件清理全部成功，串行限制峰值磁盘占用。
启动时 supervisor PID 分别为 1634、1635、1636；实际状态以进程和日志为准。
这批运行使用 `resume=null`、原 seed/holdout、原训练与评估配置。

14:30，checkpoint 覆写的分配峰值使数据盘一度只剩约 2.1 GiB。
对旧中断 weak 的 `best.pth`/`last.pth` 比较完整 ZIP payload（仅去除
torch.save 嵌入的不同文件根名）：2,731 个条目逐字节完全相同，且比较前后
文件 inode、长度、mtime 未变化。随后只删除重复 best，保留完整 last 及
Stage-1；释放 9,695,646,741 字节逻辑空间。14:31 可用空间约 16 GiB。
记录为 `interrupted-weak-best-cleanup.json`；当前训练未暂停或重启。

pre-neck 完整配置与旧 full-TFC seed=0 比较，只存在预期的输出目录、run_name
和 `tfc_cross_modal_space=pre_neck` 差异，审计保存为
`pre-neck-config-audit.json`。14:22，Stage-1 完成；全部 60 轮四位小数日志
损失均与旧基线一致，更新的审计为 `pre-neck-stage1-progress-audit.json`。
这仍不能替代模型张量级检查。

`diagnose_ema_bn.py --original-only` 新增固定终点独立复算模式，要求 epoch
等于配置的 Stage-1+Stage-2 总轮次，不做 BN 重估，比较 EMA/raw mAP 与
checkpoint 记录，差异超过 1e-6 则失败。已在旧 full-TFC seed=0 第 70 轮
上实际执行成功：EMA `0.8894528322634413`、raw `0.887560189343957`，
两者与 checkpoint 差值均为 0。证据为 `baseline-original-verification.json`。
这验证了后续三组独立复算所用的路径，不代表三组训练已完成。

新目录 `scripts/verify_queue.py` 等待各组训练及归档的 `.exit=0`，随后使用
该组记录的原始配置和对应源码快照执行 `--original-only`，结果写入
`verification/<run>.json`/`.log`，另记 `.verify.exit`。复算串行执行，
不会改写 checkpoint 或进行 BN 重估；验证队列启动不代表验证已经通过。

`scripts/audit_stage1.py` 等待 pre-neck 出现 Stage-2 第 1 轮日志后，比较其
不可变 Stage-1 checkpoint 与旧 full-TFC seed=0 的全部 `model_state` 张量
和 extra state，结果写入 `pre-neck-stage1-model-audit.json`。14:27 检查完成：
全部 1,800 个张量及 extra state 完全相等，无差异。此检查不覆盖 optimizer
和随机数状态，不能把它扩展成完整训练轨迹确定性的证明。

pre-neck 首轮 Stage-2 日志 EMA mAP=0.4736、raw mAP=0.5804，TFC 各项
均有限，跨相机覆盖率为 0.9967；仅证明训练已正常进入目标阶段，不作为
第 10 轮的收益判断。

### pre-neck 固定终点（已完成并独立复算）

15:03 完成训练及归档，`.train.exit`、`.exit`、`.verify.exit` 均为 0。
独立验证恢复归档第 70 总 epoch（Stage-2 第 10 轮），原始 EMA/raw mAP
均与 checkpoint 完全一致，未进行 BN 重估。比较脚本验证与旧 full-TFC
seed=0 唯一 checkpoint 元数据差异为新增 `tfc_cross_modal_space=pre_neck`。

| 配方（seed=0） | 第 10 轮 EMA mAP | raw mAP |
|---|---:|---:|
| 旧完整 TFC | 0.8894528322634413 | 0.8875601893439570 |
| pre-neck | 0.8954759569686087 | 0.8940880565989852 |
| 无 TFC | 0.9052934480442937 | 0.9056560925009091 |

pre-neck 比旧完整 TFC 提高 **0.602312 个百分点**，仍低于无 TFC
**0.981749 个百分点**，未达到预定“超过无 TFC”的候选筛选标准。
第 9 轮日志 mAP=0.8960 不是主终点。该结果说明路径修改能改善此 seed 的
完整 TFC 配方，但不足以单独解释或消除 TFC 的全部负面净贡献；仍需 weak
和 no-cross-modal 两组，以及针对关键发现的复核。

归档路径为新目录 `checkpoints/prcc-448-e10-tfc-pre-neck-s0/`，保留
Stage-1 与最终 Stage-2 权重。SHA-256 分别为
`dff855cae516c0aae518705b063e271024fc7c400d8ddca12cf83b5110850a2d`、
`161fbf27b95c947aecb954301672183779dc59a73efb0ebd9cadbd4d68f82c16`。
证据为 `pre-neck-final-comparison.json`、`configs/<run>.archive.json`、
`verification/<run>.json` 及三份退出记录。

weak 已自动从头启动，训练 PID=6685；no-cross-modal 等待 weak 完成归档。
独立验证队列 PID=3441 已转为等待 weak。进程编号仅为此时的运行记录。

`audit_stage1.py` 已改为按 variant 选择工作目录和日志，复用同一张量比较
逻辑。weak/no-cross-modal 的检查均在对应首轮 Stage-2 日志出现后执行；
15:46 恢复连接后，weak 的检查已完成：全部 1,800 个模型张量和 extra state
与旧 full-TFC seed=0 完全相等，结果为 `weak-stage1-model-audit.json`。
本地复核其 60 轮 Stage-1 四位小数损失也均与 pre-neck 日志一致，保存为
`weak-stage1-log-audit.json`。这排除了本次 weak 对照的 Stage-1 模型起点差异，
不代表后续随机数状态或训练轨迹完全相同。

此时 weak 已完成 Stage-2 第 3/10 轮，训练 PID=6685 仍在运行；
no-cross-modal 与独立验证队列保持等待，尚不能报告 weak 最终收益。
no-cross-modal 的 Stage-1 张量检查也仍在等待对应训练开始。

### weak 固定终点（已完成并独立复算）

16:15 完成归档，16:16 独立复算完成；`.train.exit`、`.exit`、`.verify.exit`
均为 0。独立恢复第 70 轮权重的 EMA/raw mAP 与 checkpoint 差值均为 0。
比较脚本确认与旧 full-TFC seed=0 的唯一 checkpoint 元数据差异为
`tfc_weight: 1.0 → 0.2`，Stage-1 模型张量一致性见上文。

| 配方（seed=0） | 最终 EMA mAP | raw mAP |
|---|---:|---:|
| 旧完整 TFC | 0.8894528322634413 | 0.8875601893439570 |
| weak（保留全部 TFC 结构，整体权重 0.2） | 0.9071781189470214 | 0.9066233890712189 |
| 无 TFC | 0.9052934480442937 | 0.9056560925009091 |

weak 相对旧完整 TFC 的 EMA 提高 **1.772529 个百分点**；相对无 TFC 提高
**0.188467 个百分点**（raw 提高 **0.096730 个百分点**）。因此通过预定
seed=0 候选筛选，支持当前配方的整体 TFC 强度不合适，且保留所有子项仍可
改善此终点。它不能证明所有子项分别过强，或将收益全部归于某一个机制；
小幅超过无 TFC 也不等于统计稳定优势。训练 seed=1 及新 holdout 的配对
复核尚未开始，仍是通过筛选后需要完成的验证。

证据：`weak-final-comparison.json`、`verification/prcc-448-e10-tfc-weak-s0.json`、
`configs/prcc-448-e10-tfc-weak-s0.archive.json` 与三份退出记录，已备份本地。
Stage-1 SHA-256 为
`c428df366f48dc23b423eaa288efb71e8c6602549c616a93f993ed26cc1e935d`；
最终 Stage-2 为
`725787a3a95305166bdeb6c0c7054cd8a68144b3ea53bf2de9b04ac5b8e0ac82`。

no-cross-modal 已自动启动。核对它实际生成的完整配置，相对旧 full-TFC
仅有输出路径、run_name 和预定的三个权重差异；补偿后的有效系数保持原值。
记录为 `no-cross-modal-config-audit.json`。这一组训练、起始模型张量核验和
最终独立复算仍未完成，不能提前填入最终结果表。

16:46，no-cross-modal 完成全部 60 轮 Stage-1，逐轮四位小数日志损失与
旧 full-TFC seed=0 完全一致，证据为 `no-cross-modal-stage1-log-audit.json`。
16:49 完成 Stage-2 首轮后，张量核验也通过：全部 1,800 个模型张量及
extra state 完全相同，无差异，证据为 `no-cross-modal-stage1-model-audit.json`。
至此三组的 Stage-1 模型起点均已逐张量确认一致；这不等同于 optimizer 或
完整 RNG 状态一致。no-cross-modal 的固定末轮结果和独立复算仍在等待。

### no-cross-modal 固定终点及三组汇总（均已独立复算）

恢复监控时，no-cross-modal 的训练、归档和独立复算三项退出码均为 0。
最终第 70 轮 EMA/raw 指标与独立复算差值均为 0；随后直接比较两个
checkpoint 元数据，唯一差异为预定的 `tfc_cross_modal_weight: 0.5→0`、
`tfc_weight: 1→2.1/2.6`、`tfc_transfer_reg_weight: 0.01→0.01*2.6/2.1`。
因此其余 TFC 主项和 transfer KL 的有效系数保持不变。

| 配方（训练 seed=0、holdout seed=0） | 最终 EMA mAP | raw mAP | EMA 相对旧完整 TFC（百分点） |
|---|---:|---:|---:|
| 旧完整 TFC | 0.8894528322634413 | 0.8875601893439570 | 0 |
| no-cross-modal | 0.8942215191905603 | 0.8927941362831949 | +0.476869 |
| pre-neck | 0.8954759569686087 | 0.8940880565989852 | +0.602312 |
| 无 TFC | 0.9052934480442937 | 0.9056560925009091 | +1.584062 |
| weak（0.2） | 0.9071781189470214 | 0.9066233890712189 | +1.772529 |

删除直接跨模态项只挽回部分差距，仍比无 TFC 低 **1.107193 个百分点**；
pre-neck 比删除该项高 **0.125444 个百分点**，这点差异不能宣称稳定优劣。
三组结果共同表明，单独修正或删除直接项不足以消除本配方的负面净贡献，
整体降权是这轮唯一超过无 TFC 的候选。各项之间存在训练相互作用，不能
把上述差值相加或换算成“各子项造成多少比例损失”的因果分摊。剩余中心
约束与跨相机项分别造成多少 mAP 变化，当前对照不能进一步单独归因。

证据为 `no-cross-modal-final-comparison.json`、对应独立复算 JSON、归档
清单和三份退出记录，均已备份本地。Stage-1 SHA-256 为
`65086a6f51ae38ae4d28f4e5ff0a1db424f62901d46969656ef2cefdcd1a1994`；
最终 Stage-2 为
`978489e8f7ca2e83a3f1957985bcbf02a1954a49821b9d5c21d33a54bb1afd3e`。
checkpoint 元数据比较读取归档盘耗时较长，进程在 I/O 等待后正常完成，
没有因观察超时而重启。三个原定对照均已完成，但 weak 的跨种子和新
holdout 复核仍属于未完成的目标工作。

### weak 候选复核队列与第二训练种子结果

16:30 前后，在独立目录 `/autodl-fs/data/t2c-tfc-followup-20261010` 安排以下
三次从头训练；固定第 10 轮原始 EMA，沿用 448×224、LR、LLRD、EMA 及
全部既定配置。此计划在读取这些新运行的结果前确定，不扫描更多权重或
holdout 来择优。

| 顺序 | run name | 训练 seed | holdout seed | 比较基线 |
|---|---|---:|---:|---|
| 1 | `prcc-448-e10-tfc-weak-s1-h0` | 1 | 0 | 已完成的 no-TFC seed=1 |
| 2 | `prcc-448-e10-tfc-no-tfc-s0-h1` | 0 | 1 | 新 holdout 的配对基线 |
| 3 | `prcc-448-e10-tfc-weak-s0-h1` | 0 | 1 | 上一行同种子、同 holdout |

由 `scripts/experiments/run_tfc_replications.sh` 通过 `nohup setsid` 运行，
先等待当前 no-cross-modal 完成训练、归档、独立复算，以及重复权重清理
成功。工作权重目录为 `/root/autodl-tmp/tfc-followup-checkpoints`，仍使用
既有未修改 control 源码快照。每组结束后保存 Stage-1+最终权重并独立复算，
任一步失败就停止后续队列。新脚本副本与当前运行中的旧 runner 分开保存。

`run_tfc_rescue.py` 现支持显式训练/holdout seed 和 no-TFC 对照，新运行名
均包含两种 seed。`verify_tfc_runs.py` 从实际命令记录恢复配置并复算；
`compare_stage1_models.py` 比较全部模型张量及 extra state；
`summarize_tfc_pair.py --variant weak-vs-no-tfc` 要求元数据唯一差异为
`tfc_weight: 0 → 0.2`。模型起点比较失败也会停止队列并保留差异文件。
这些流程的 CLI、Ruff、compileall、Shell 语法检查通过；runner 的五种
配置组合通过模拟训练子进程检查，实际检查了参数、归档哈希、退出记录和
本次工作文件清理。此 smoke check 不替代真实训练与复算。

复核分别报告两个训练种子在原 holdout 上的差值，以及新 holdout 的配对
差值。若任一复核没有改善，应明确报告不稳定性，不把 seed=0 的小幅领先
推广为可靠通用收益。

18:47 核验：第一组 `weak-s1-h0` 已完成训练、归档、独立复算，三项退出码
均为 0。独立复算的完整指标字典与 checkpoint 比较记录完全一致，EMA/raw
mAP 差值均为 0。其 Stage-1 的全部 1800 个模型张量及 extra state 与旧
完整 TFC seed=1 完全相同；最终元数据相对同种子 no-TFC 的唯一差异为
`tfc_weight: 0 → 0.2`。完整配置审查也已确认训练 seed=1、holdout seed=0。

| 原 holdout、固定最终轮 | 无 TFC EMA mAP | weak EMA mAP | weak 收益（百分点） |
|---|---:|---:|---:|
| 训练 seed=0 | 0.9052934480442937 | 0.9071781189470214 | +0.188467 |
| 训练 seed=1 | 0.8976359937623265 | 0.9026414184908890 | +0.500542 |

两种子的平均配对收益为 **+0.344505 个百分点**。seed=1 的 raw mAP 为
`0.9035803247881558`，相对无 TFC 的 `0.8999842359341771` 提升
**0.359609 个百分点**。这支持整体降权的收益并非仅在训练 seed=0 出现；
但两者共享同一 holdout，不构成跨划分稳定性或统计显著性的证明。

证据保存在 followup 目录的 `weak-s1-h0-final-comparison.json`、
`weak-s1-h0-stage1-comparison.json`、`weak-s1-h0-evidence-audit.json`，以及
对应配置、归档清单、独立复算 JSON 和退出记录，均已备份本地。Stage-1
SHA-256 为 `c158af481dded6e5e0eb2841798598fef098706d15f12651324f0d467a23275f`；
最终权重为 `e1846793937372c359b1d5aaa415dc880de2248586905f656f8e82c310f9ee8c`。

新 holdout 的 no-TFC 配对基线已由同一队列自动启动，实际训练进程
PID=20886，参数为训练 seed=0、holdout seed=1；随后执行同划分 weak。
基线的完成结果如下，跨 holdout 配对复核仍是本目标的待完成工作。

另使用活动 control 快照的 `load_prcc_split(..., "train")` 和
`split_prcc_holdout` 核验实际身份划分。每个 holdout 均为 130 个训练身份、
20 个验证身份，训练与验证身份交集为 0。seed=0/1 的验证身份仅有原始 PID
149、291 重合，即新划分替换了 18/20 个验证身份；它们仍来自同一数据集，
不是两个完全独立的数据集。两组的训练/图库/换衣查询/同衣查询图像数分别为
`15634/718/877/667` 与 `15434/810/902/750`，因此只在各自划分内作配对比较，
不把跨划分 mAP 绝对值差异当作模型收益。审查仅枚举训练文件名，不读取测试
数据或图像像素；结果与所用 data 模块哈希保存在 `holdout-identity-audit.json`。

### 新 holdout 基线完成，最后一组 weak 已启动

19:50，新 holdout 的 no-TFC 基线完成训练、归档和独立复算，三项退出码
均为 0。完整日志已备份，核对 60 个 Stage-1 和 10 个 Stage-2 轮次均无缺失。
原始 EMA/raw 的独立复算与 checkpoint 指标差值均为 0，固定第 70 轮结果为：

| 训练 seed=0、holdout seed=1、无 TFC | mAP |
|---|---:|
| 原始 EMA（主指标） | 0.8689918653297853 |
| raw | 0.8689440882106506 |
| image-only EMA | 0.8679047848950254 |
| 同衣 EMA | 0.9974531135837822 |

EMA rank-1 为 `0.8946784922394678`。不同 holdout 的查询和图库不同，
不能将本表与旧 holdout 的 mAP 差直接解释成 TFC 收益或模型退步。

Stage-1 归档 SHA-256 为
`9e516ca2756354e25fcaaa9458d503e64dfd43a6db1fe2902fb2c1a3f6f09ecf`；
最终权重为 `7f918f85309eaf7513e51c2ab5e2e2f9537f5be5f99041430732b8b8b6b8d19a`。
对应独立复算 JSON、配置、命令、归档清单和退出记录均已备份本地，汇总为
followup 目录的 `no-tfc-s0-h1-evidence-audit.json` 和
`no-tfc-s0-h1-training-curve.json`。

队列随后自动启动 `prcc-448-e10-tfc-weak-s0-h1`。完整生成配置相对上述基线
仅 `tfc_weight: 0→0.2`、run name 和 checkpoint 路径不同；训练 seed=0、
holdout seed=1 相同，仍使用 control 源码快照。证据为
`weak-s0-h1-config-audit.json`。19:52 已有前三轮 Stage-1 日志，尚无最终
结果；Stage-1 张量相等、最终 checkpoint 元数据配对及 mAP 比较仍待完成。

20:21，weak 完成全部 60 轮 Stage-1 并生成 `stage1_last.pth`，随后进程继续
运行。与新 holdout 无 TFC 基线逐行比对，60 轮的所有日志字段完全相同。
证据为 `weak-s0-h1-stage1-log-audit.json`，并保存独立的
`weak-s0-h1-stage1-snapshot.log`，避免后续追加日志改变快照哈希。这是四位
小数日志一致性检查，不替代已排队的模型张量精确比较，也不证明完整 RNG
或优化器状态相等。

### 新 holdout 最终配对：负结果已独立验证

21:03，预定复核队列退出码为 0，所有训练和验证进程均已结束。weak 的训练、
归档、独立复算退出码均为 0，原始 EMA/raw 指标与 checkpoint 差值均为 0。
随后对比两组 Stage-1 的 1800 个模型张量和 extra state，全部完全相同；
最终第 70 轮 checkpoint 元数据的唯一差异为 `tfc_weight: 0→0.2`。

| holdout seed=1、训练 seed=0 | 无 TFC | weak（0.2） | weak 差值（百分点） |
|---|---:|---:|---:|
| EMA mAP | 0.8689918653297853 | 0.8627207004297557 | −0.627116 |
| raw mAP | 0.8689440882106506 | 0.8607898577362535 | −0.815423 |

weak 的 EMA rank-1 为 `0.8880266075388027`，image-only EMA mAP 为
`0.8624823086444440`，同衣 EMA mAP 为 `0.9977458218120829`。同衣表现
良好并未阻止换衣指标下降，不能用辅助指标替换既定主指标。

weak 的 Stage-1 SHA-256 为
`0ed7faf76b9ef2db00dd3a6b560774212800ebf6fad86c4f39babf922250a045`；
最终权重为 `9c7631950ae500e2509689366693b71df04ac8f10a7ac260abdfb415acd4166b`。
证据包括 `weak-s0-h1-stage1-comparison.json`、
`weak-s0-h1-final-comparison.json`、两组独立复算 JSON、
`holdout1-pair-evidence-audit.json` 和 `holdout1-training-curves.json`。
曲线文件保留四位小数日志，精确末轮指标以 checkpoint 比较和独立复算为准。

这一负结果按预定标准保留：不新增权重扫描、不延长本组训练、不另挑划分，
也不改用中途最好轮。它把结论收敛为“降权能缓解原划分上的负贡献，但尚未
得到跨划分稳定提升”，并支持继续研究后期约束及目标函数结构，而非宣称
TFC 已被稳定挽救。

最终产物审查确认六次新实验均保留完整配置、启动命令、日志、独立复算和
Stage-1/末轮权重；四组原始基线的八个阶段权重仍存在。归档权重大小与归档
清单一致，六份冻结复核脚本及源码压缩包哈希一致。大权重的 SHA-256 已在
各自归档时核验，本次清单检查没有重新读遍所有大文件。审查记录为
`retained-artifacts-audit.json`；当前代码的 342 项 unittest 全部通过，
compileall、训练 CLI help、评估 CLI help 及 diff 检查也均通过并保留输出。

### 为复核释放归档空间

旧 no-TFC seed=0、no-TFC seed=1、full-TFC seed=1 的最佳轮均为最终轮。
对三组归档 `best.pth` / `last.pth`，去掉 ZIP 文件名根前缀后，逐个成员
逐字节比较，且检查文件 inode、大小、mtime 在比较期间不变；只有全部
相等才删除重复 best，保留原始 last。三组均已成功，释放约 27 GiB，归档盘
可用空间恢复到约 56 GiB。没有删除独有的中间最佳轮、Stage-1 或末轮权重。

清理记录位于 restart 目录 `duplicate-best-cleanup/<run>.json`，包含内容
摘要、成员数量、保留路径、删除路径、字节数和完成标志；本地已备份到
`runs/experiments/20261010-tfc-followup/`。旧 `.sha256` 清单保留为历史记录，
其中这三个已去重 best 的条目应结合清理记录读取，不能再视为文件仍存在。
清理进程退出码为 0。首个 shell 启动因 PID 文件创建竞态没有实际启动任务，
修正为子进程独占写 PID 后成功执行；失败 PID 记录保留，未启动重复清理。
删除逻辑已用相同内容、不同内容、未完成状态三个本地样例检查，后两种均
保留文件。后续队列保留磁盘余量检查，空间不足时停止，不删除唯一权重。

## 梯度诊断

`scripts/experiments/diagnose_tfc_gradients.py` 使用上一轮完整 TFC seed=0
最终 raw checkpoint，在 8 个训练 PK 批次上计算各项损失相对于 BNNeck 前
视觉特征的梯度范数，以及它们与 `L_id + L_triplet` 梯度的余弦。包含各子项
实际有效权重。使用训练增强及 BN batch statistics，不读取 holdout/test
图像、不执行 optimizer step，也不改写 checkpoint；每批诊断后回滚原型。

这是共享视觉特征处的局部梯度诊断，不是视觉塔所有参数的梯度，也不能单独
证明对验证集的因果影响。结果保存为 `gradient-diagnostic-s0-final.json`
及同名日志，损失值大小不能替代该梯度测量。

首轮诊断已成功完成，8 批次相对于分类加 triplet 的结果如下：

| 损失项（含实际权重） | 平均梯度余弦 | 负余弦批次数 | 平均梯度范数比 |
|---|---:|---:|---:|
| local | 0.06248 | 0/8 | 0.13589 |
| global | 0.08471 | 1/8 | 0.19051 |
| cross-modal | 0.01152 | 1/8 | 0.12470 |
| cross-camera | 0.13788 | 0/8 | 0.03162 |
| TFC 合计 | 0.08617 | 1/8 | 0.35749 |

cross-modal 的余弦范围为 `[-0.01248, 0.02514]`，在该末轮状态下接近正交，
没有证据表明它持续产生强烈反向梯度；其损失数值较大，也不等于梯度主导。
此前“空间不同可能造成冲突”仍是待检验假设，不能据此把跨模态项认定为根因。
该结果不替代跨轮次、跨种子诊断或完整 mAP 对照，三组实验继续按预定方案运行。

补充读取同一基线 Stage-1 第 60 轮权重，模拟进入 Stage-2 时的特征梯度。
此诊断只加载模型权重，不恢复 Stage-2 optimizer/EMA，也不是续训。
每个批次都从冷启动原型开始并回滚，因此不能解释为连续 8 个优化步骤。
结果保存为 `gradient-diagnostic-s0-stage1-final.json`。

| 损失项（含实际权重） | 平均梯度余弦 | 负余弦批次数 | 平均梯度范数比 |
|---|---:|---:|---:|
| local | 0.00159 | 4/8 | 0.01220 |
| global | 0.00805 | 1/8 | 0.01735 |
| cross-modal | 0.00011 | 3/8 | 0.00760 |
| cross-camera | 0.00803 | 1/8 | 0.02886 |
| TFC 合计 | 0.00776 | 2/8 | 0.05076 |

初始化时 cross-modal 余弦为 `[-0.00930, 0.01062]`，仍近似正交，梯度
范数仅为分类加 triplet 的约 0.76%。合计 TFC 相对梯度范数从初始化探针的
约 5.08% 增至末轮的 35.75%；两端测量提示相对影响随训练状态变化，不能
据此推断中间轮次单调增长。这进一步排除了仅凭损失值就认定“跨模态项
一开始压倒主任务”的解释，但未排除训练过程中其他状态下的冲突。

### 相同初始化状态下切换直接对齐路径

新增 `--probe-cross-modal-space` 仅在严格加载并验证 checkpoint 后替换诊断的
loss config，不修改 checkpoint 元数据、模型权重或训练配置，也不执行优化。
使用已证明与旧基线完全相同的 pre-neck Stage-1 第 60 轮模型，分别诊断
post-neck/pre-neck 路径；每组仍为相同 seed 下 8 个训练 PK 批次，每批冷启动
原型并回滚。两组分类+triplet、anchor、local、global、cross-camera 的每批
损失、梯度范数和参考余弦全部精确一致。

| 直接跨模态项 | post-neck | pre-neck |
|---|---:|---:|
| 平均带权损失 | 0.153565 | 0.159222 |
| 共享视觉特征处平均梯度范数 | 0.00280533 | 0.00142488 |
| 相对分类+triplet 的平均梯度范数比 | 0.00760367 | 0.00386441 |
| 与分类+triplet 的平均梯度余弦 | 0.000113 | 0.001498 |
| 负余弦批次 | 3/8 | 3/8 |

在这个初始化状态下，pre-neck 的直接梯度范数约为 post-neck 的 51%，
而标量损失略大。这实测支持“路径改变也改变有效约束强度”的解释限制，
不能把未来可能出现的 mAP 收益全部归因为消除空间冲突；两者方向仍接近
正交，当前也没有强烈反向梯度证据。此比例不保证在训练后期保持不变。
结果为新目录的 `stage1-gradient-post_neck.json`、
`stage1-gradient-pre_neck.json`、`stage1-gradient-space-comparison.json`。

### 相同末轮模型上的配对复核

使用已独立验证的 pre-neck 第 70 轮 raw 模型，保持同一 checkpoint、相同
8 个训练批次及原型回滚规则，仅切换诊断的直接对齐路径。后置路径是对此
pre-neck 模型的反事实计算，不是旧 full-TFC 模型的末轮状态。

| 直接跨模态项 | 后置路径（反事实） | 前置路径（实际配置） |
|---|---:|---:|
| 平均带权损失 | 0.161310 | 0.118966 |
| 共享视觉特征处平均梯度范数 | 0.00175995 | 0.00220288 |
| 相对分类+triplet 的平均梯度范数比 | 0.118309 | 0.146719 |
| 与分类+triplet 的平均梯度余弦 | 0.012555 | 0.001070 |
| 负余弦批次 | 1/8 | 3/8 |

其余五项的每批损失、梯度范数和余弦仍精确一致。末轮前置梯度约为后置
的 1.25 倍，与初始化时约 0.51 倍相反；总 TFC 的相对梯度范数约为
34.43%/34.01%，接近。因此无法用“前置路径始终减弱跨模态梯度”概括其
训练作用，也不能只靠较低的末轮损失值解释 mAP。两种路径的直接梯度仍
大致与分类+triplet 正交，总 TFC 平均余弦约 0.095/0.100，8 批次均为正；
这里依然没有持续强烈梯度对抗的证据。以上均是共享特征处的局部诊断，
不排除训练中其他状态或参数层面的冲突，也不证明泛化因果机制已确定。
结果为 `stage2-gradient-post_neck.json`、`stage2-gradient-pre_neck.json` 和
`stage2-gradient-space-comparison.json`。

### 相机分组检查

对旧 full-TFC seed=0 末轮重新运行同一 8 批次诊断，把共享特征梯度按样本
相机分组。全部总体损失、范数及余弦精确复现此前结果；各相机分组的范数
平方和也与整体范数平方一致。数据报告 raw camera IDs `[1, 2, 3]`，结合
`PRCC_CAMERA_IDS` 对应 A/B/C。分组统计不是相机独立损失的梯度，因为 BN
和成对损失会耦合批次中的不同行。

| 相机 | 总 TFC 平均余弦 | 最小余弦 | 负余弦批次 | 总 TFC/主任务平均范数比 |
|---|---:|---:|---:|---:|
| A | +0.03672 | −0.06209 | 3/8 | 0.39891 |
| B | +0.08141 | −0.05097 | 2/8 | 0.31574 |
| C（换衣） | +0.09505 | −0.03357 | 1/8 | 0.39447 |

直接跨模态项在 A/B/C 的平均余弦分别为 +0.00738、+0.00931、+0.01882；
跨相机项在 C 的平均余弦约 +0.15900。这个末轮样本检查未发现被总体平均
掩盖的、针对换衣相机的持续强负向梯度，故暂不追加仅针对某相机“反向冲突”
的训练变体。结论仍限于这 8 批次、此模型状态与共享特征层。
证据为 `gradient-camera-baseline-s0.json` 及同名 `-summary.json`。

## 训练动态复核（10 月 10 日）

从旧 full-TFC/no-TFC 两个训练种子的完整日志逐轮提取 EMA/raw mAP，保留
四位小数日志精度，保存为 `baseline-training-dynamics.json`。两种子均出现
相同方向变化：full-TFC 的 EMA 在第 1–4 轮领先，第 5–10 轮落后；raw
在第 1–3 轮领先，第 4–10 轮落后。

| Stage-2 轮数 | seed=0：full−no TFC EMA（百分点） | seed=1（百分点） |
|---|---:|---:|
| 1 | +4.09 | +3.67 |
| 4 | +0.42 | +0.56 |
| 5 | −0.19 | −0.55 |
| 10（checkpoint 精确值） | −1.58406 | −0.29541 |

这不支持“本配方里 TFC 只是前期收敛较慢”的解释，反而提示它可能有早期
收益、后期代价。结合共享特征处 TFC 相对梯度范数从初始化探针约 5.08%
升至末轮约 35.75%，后期约束强度是值得检验的机制假设。两端梯度与逐轮
验证曲线不能证明持续 TFC 就是唯一原因，也不能直接证明衰减权重会提高
mAP。当前三组仍按原方案完成；若整体降权有效而直接跨模态项调整解释
不足，可优先考虑保持早期 TFC、后期降低权重的针对性复核。此为事后诊断，
不改变第 10 轮主终点，不把中间峰值重新选为成功标准。

补充将已完成实验画为相对 no-TFC 的 EMA mAP 差值曲线，保存为
`tfc-holdout-dynamics.png`、同名 SVG 与逐点 JSON。图中 seed=0 包含旧完整
TFC、pre-neck、weak、no-cross-modal；右图复核旧完整 TFC 在两个训练种子上的变化。前 9 轮
使用四位小数日志，第 10 轮替换为已核验的精确 checkpoint 指标。weak 在
第 5–6 轮仍稍落后、第 7 轮接近、第 8–10 轮小幅领先，说明不能用它早期
较小优势直接推断最终劣势，也不能把一次末轮小幅领先当成稳定收益。

绘图脚本为 `scripts/experiments/plot_tfc_dynamics.py`，通过
`uv run --no-sync --with matplotlib==3.11.2 python ...` 的独立附加环境运行，
未修改项目依赖。它检查完整 10 轮、固定 holdout/EMA 元数据、日志末轮舍入
一致性和 rescue 组独立复算通过状态；no-cross-modal 完成后已同步最终比较、
日志和验证状态并重新绘图。已直接查看更新后的 PNG，四条曲线、坐标和图例
可读；这不是置信区间、测试集结果或
中途峰值选择的依据。

## 原型几何诊断（10 月 10 日）

`scripts/experiments/diagnose_tfc_geometry.py` 只读取旧完整 TFC 两个种子的
最终训练原型，不加载图像塔、不访问验证或测试图像。诊断显式使用 initialized
掩码，按相机选取有效身份，跨相机只比较共同初始化的身份。两组均有 389 个
已初始化身份—相机原型；相机索引 0、1、2 分别有 130、129、130 个有效身份。
输出为 `geometry-s0-final.json`、`geometry-s1-final.json`。

10 月 10 日补充核对 seed=0 checkpoint 的 `identity_camera_counts`：
唯一无样本的组合为训练身份索引 63、相机索引 1，恰好对应未初始化项。
`observed_but_uninitialized_pairs` 和 `initialized_without_training_samples`
均为空；因此 389/390 的覆盖不是该最终状态的原型漏更新证据。
结果保存在新目录 `geometry-s0-count-audit.json`。

| 量（三个相机的范围） | seed=0 | seed=1 |
|---|---:|---:|
| 文本中心平均向量范数 | 0.8200–0.8258 | 0.8199–0.8212 |
| 不同身份文本中心平均 cosine | 0.6699–0.6795 | 0.6697–0.6719 |
| 视觉中心平均向量范数 | 0.0397–0.0558 | 0.0403–0.0574 |
| 匹配身份的视觉—文本中心平均 cosine | 0.1776–0.1897 | 0.1820–0.1906 |
| 视觉中心检索同相机训练文本中心 Top-1 | 99.22%–100% | 99.23%–100% |

文本中心具有较大的共同分量，而 BNNeck 后视觉中心近似居中；这种差异在
两个种子上都存在。但文本中心仍保留身份区分度，不能称为身份信息坍塌，
训练原型检索率也不是 holdout mAP。

仅在几何诊断中减去文本中心均值后，匹配 cosine 增至约 0.31–0.34，但训练
原型 Top-1 没有一致提升。因此不能把去均值直接宣布为修复或模型收益，
目前也未把它加入训练配置。

相机转移矩阵在两个种子上也相似：索引 0→1 约 0.586、1→0 约 0.589，
对应 prior 约 0.5；0/1→2 约 0.411–0.414。它偏向更相似的 0/1 原型，
但幅度有限，且该项在前述梯度诊断中的范数约为分类加 triplet 的 3.16%。
这仍不足以归因为“相机转移塌缩”。

### 转移权重目标的解析与数值检查

实现中的跨相机项为 `logsumexp(全部候选分数) - logsumexp(正样本分数 +
log w)`，其中 `w` 在该样本有效的正相机集合上归一化。固定特征与原型，
对这些相机的 transfer logits 求导，结果为
`w - softmax(正样本分数 + log w)`。因此在权重均匀时，较高分的正相机
得到负梯度，梯度下降会增大它的权重；这解释了该目标为何可能偏向容易的
正匹配。这里分数包含温度缩放，不能直接用未经缩放的 cosine 代入。

通过生产 `CameraAwareTFCBank.loss` 做三组可控原型探针：两个正相机的
cosine 为 `(0.8, 0.4)`、`(0.4, 0.8)`、`(0.6, 0.6)`，温度 0.07、
初始权重均为 0.5。跨相机项对两列 transfer logits 的梯度分别为
`(-0.49671236, +0.49671236)`、反向值和 `(0, 0)`；与上述解析式的最大
误差为 `2.98e-8`。先验处 KL 梯度为 0，偏离先验后 KL 会参与约束。
探针仅证明目标的局部方向，没有测量 PRCC mAP；结合真实转移权重的有限
偏移和该子项较小的视觉梯度，尚不能认定它解释了完整 TFC 的泛化损失。
先完成已定三组对照，不据此直接替换相机转移目标。

诊断源码与结果保存于新目录 `scripts/probe_transfer_direction.py` 和
`transfer-direction-probe.json`；本地源码为 ignored 实验目录下
`operations/probe_transfer_direction.py`。Ruff 检查、格式化和实际数值探针
均通过，不修改训练实现或活动实验。

### 低权重正样本的分数梯度（进一步定位）

上述目标还存在一个更具体的行为：分母没有使用转移权重，对正样本分数
`s_j` 的导数为 `softmax(全部候选)_j - softmax(正样本分数 + log w)_j`。
若某正相机的权重较小，第二项可能小于第一项，导数变正；单独降低该正样本
分数反而会降低损失。导数对象是温度缩放后的分数，不是模型参数；共享特征
更新会同时改变许多分数，不能直接等同于实际一步更新必然推远该正样本。

新增 `scripts/experiments/diagnose_tfc_positive_scores.py`，严格加载保存的
训练原型及转移矩阵，用融合训练原型作为查询替身，比较 learned transfer
和保持原型不变的 uniform transfer 反事实。重建的损失及查询梯度均与
生产 `_cross_camera_loss` 比较通过，两个真实基线的查询梯度最大差异为 0。
只读取 raw checkpoint 的训练原型，不读取图像或改变保存的模型。

| 正相机方向 | seed=0：正导数/有效正样本 | seed=1 | 平均分数导数（seed=0/1） |
|---|---:|---:|---:|
| A→C | 128/130 | 128/130 | +0.045686 / +0.045618 |
| B→C | 128/129 | 128/129 | +0.042041 / +0.041888 |
| C→B | 129/129 | 128/129 | +0.054482 / +0.057907 |
| A→B、B→A、C→A | 均为 0 | 均为 0 | 均为负 |

计数阈值为每查询分数导数 `>1e-6`。均匀权重反事实下，两种子所有相机方向
的正导数计数均为 0。另有受控合成探针：0.59/0.41 权重下的低权重正相机
出现正导数，均匀权重下仅剩容差内舍入误差。结果保存为新目录
`positive-scores-s0.json`、`positive-scores-s1.json` 和本地
`positive-scores-synthetic.json`；诊断源码已同步远端 `scripts/`。

这比“转移矩阵略偏向容易相机”更具体，证明当前目标在两组已训练原型状态
上具有上述局部行为。但这里使用训练身份文本融合的原型查询替身，真实
图像检索特征使用全局+相机文本，两者不能混同。需要在真实训练图像特征上
继续检查，再通过有控制的训练比较评估净 mAP 影响。当前三组既定实验仍
保持原配置；本诊断不证明相机转移是唯一或主要根因。

### 真实训练图像的两种子复核

`diagnose_tfc_gradients.py --probe-positive-scores` 临时包装同一次
`forward_stage2` 调用以保存其 retrieval 输出，原输出原样返回，不增加图像
前向或 BN 更新。之后在该批更新后的相同原型上计算分数梯度，检查重建的
跨相机损失与该批原始损失误差不超过 `1e-6`，并核验解析与 autograd 梯度。
两组都严格恢复原始 full-TFC 第 70 轮 raw 权重，各检查 8 个真实训练 PK
批次，不使用验证/测试数据、不执行 optimizer step，每批后回滚原型。

seed=0 的全部原有分项损失、范数和余弦与此前 8 批诊断精确一致，说明新增
捕获没有改变这些统计。首次启动因 cwd 未设置而在数据加载前失败，日志保留
为 `positive-image-scores-s0.launch-error.log`；在 control 源码目录重跑后成功。

| 正相机方向 | seed=0：正导数/有效正样本 | seed=1 | 平均分数导数（seed=0/1） |
|---|---:|---:|---:|
| A→C | 175/178（98.31%） | 175/178（98.31%） | +0.045191 / +0.047264 |
| B→C | 135/136（99.26%） | 136/136（100%） | +0.041546 / +0.045192 |
| C→B | 187/198（94.44%） | 188/198（94.95%） | +0.041817 / +0.045349 |
| A→B、B→A、C→A | 均为 0 | 均为 0 | 均为负 |

这将原型查询线索推进为真实图像特征上的可复现局部目标行为。阈值仍为
每查询分数导数 `>1e-6`，上述值未乘 TFC 跨相机有效系数 `0.1/2.6`。
总 TFC 对主任务的特征梯度仍可能为正，因此这与此前整体梯度诊断并不矛盾。
当前证据不能量化该项造成多少 mAP 损失，也不能把局部分数偏导当成实际
参数更新后所有相似度的变化。下一步可用分子、分母一致加权的正样本目标
检验这一机制，保留原型、文本融合及有向相机转移设计；这只是待验证方向，
目前没有修改活动训练，也没有宣称新目标带来 mAP 收益。

证据为新目录 `positive-image-scores-s0.json`、`positive-image-scores-s1.json`
及同名 `-summary.json`。诊断源码的 Ruff、compileall、CLI help 和两次
实际运行通过；正式训练实现未随本诊断改变。

### weak 末轮的梯度复核

对已独立验证的 weak 第 70 轮模型运行相同 8 批诊断，保留实际配置权重。
共享 pre-neck 特征处，TFC 相对 `L_id + L_triplet` 的平均梯度范数比从旧
完整 TFC 的 **35.75%** 降为 **7.92%**。分项分别为 local 13.59%→3.13%、
global 19.05%→4.26%、直接跨模态 12.47%→2.44%、跨相机 3.16%→0.77%。
这些是向量范数比，不能把分项数值直接相加。总 TFC 的平均梯度余弦为
0.0862→0.0916，仍没有持续强反向总体梯度的证据。

同一 weak 模型仍存在低权重正样本的正分数偏导：A→C 为 175/178、B→C
为 134/136、C→B 为 183/198。因而降权减轻了该项及其他 TFC 项的有效
影响，但没有从目标函数层面消除上述局部行为。这里比较的是两个分别训练
后的模型状态，不能把所有变化解释成对同一个梯度简单乘以 0.2，也不能仅靠
这一测量将 mAP 收益唯一归因于跨相机项。
证据为 `gradient-weak-s0-final.json` 和 `weak-gradient-comparison.json`。

### 保留有向转移矩阵的修正方向（尚未训练验证）

令 `P = sum_positive(w_j * exp(s_j))`、`N = sum_negative(exp(s_j))`，其中
`w` 仍由当前有向相机转移矩阵产生，并在有效正相机上归一化。候选目标为
`log(P + N) - log(P)`，让正样本在分子、分母中使用同样权重。它仍保留
相机矩阵、文本融合原型和多正样本结构。对任一正样本分数有
`dL/ds_j = -w_j * exp(s_j) * N / ((P + N) * P) <= 0`，因而消除了上文
“单独降低某正分数也能降低该项损失”的行为。

固定特征时，相机 logits 梯度还会乘负样本质量比例 `N/(P+N)`；当正负
已充分分离时，这部分易正样本偏好会趋弱。它不保证不同正相机的吸引力
相等，也不保证共享参数更新、整体 TFC 或最终 mAP 改善。新旧目标的损失
尺度和梯度尺度不同，即便设相同外部权重，也不能说只改了一个常数偏置。

六个 FP64 合成案例覆盖均匀/非均匀正权重，以及较容易/较困难负样本，均
满足候选目标的正分数梯度非正、负分数梯度非负。源码为实验目录
`operations/probe_consistent_denominator.py`，结果为
`consistent-denominator-probe.json`。这里只证明解析性质和数值实现一致；
当前生产训练仍使用原目标，尚未启动候选目标的训练对照，不能报告其收益。

三组固定终点和复核现已完成：删除直接项和改变对齐路径都有部分恢复；整体
降权在原 holdout 的两个训练种子上超过无 TFC，在新 holdout 上则落后。
其他中心约束及跨相机项各自的 mAP 贡献尚不明确。后续若研究一致加权目标，
需另立受控训练对照，不能用这里的几何统计或末轮局部梯度代替最终检索指标。
